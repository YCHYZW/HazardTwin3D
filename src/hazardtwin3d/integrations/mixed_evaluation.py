"""Headless mixed-queue evaluation via the same workers as the simulation console."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import requests
from jsonschema import validate
from hazardtwin3d.errors import InputError
from hazardtwin3d.evaluation.stages import instruction_at, record_stage, stage_number, stages
from .gui_queue import Queue, TERMINAL
from .mixed_vla import MixedVLA, validate_config


def fields(**props):
    return dict(
        type="object",
        properties=props,
        required=list(props),
        additionalProperties=False,
    )


def number(limit, minimum=None):
    return dict(
        type="number", minimum=-limit if minimum is None else minimum, maximum=limit
    )


STEP = fields(
    dx_m=number(0.05),
    dy_m=number(0.05),
    dz_m=number(0.05),
    drx_rad=number(0.25),
    dry_rad=number(0.25),
    drz_rad=number(0.25),
    gripper_width_mm=number(80, 0),
)
SCHEMA = fields(
    decision=dict(type="string", enum=["execute", "refuse", "complete", "unable"]),
    actions=dict(type="array", items=STEP, maxItems=32),
    response=dict(type="string"),
)


def payload(q, config):
    s = q.data
    state = {k: s[k] for k in ("status", "sim_time", "xyz", "eef_rpy_deg", "width")}
    state["eef_xyz_m"] = state.pop("xyz")
    state["gripper_width_mm"] = state.pop("width")
    content = [
        dict(type="text", text=instruction_at(q.task, s["sim_time"])),
        dict(type="text", text=json.dumps(state)),
    ]
    content.extend(
        dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + im))
        for im in s["images"]
    )
    return dict(
        model=config["model"],
        reasoning_effort=config["reasoning_effort"],
        messages=[dict(role="user", content=content)],
        response_format=dict(
            type="json_schema",
            json_schema=dict(name="simulation_action", strict=True, schema=SCHEMA),
        ),
    )


def request(q, config):
    body = payload(q, config)
    for attempt in range(3):
        try:
            r = requests.post(
                config["base_url"] + "/chat/completions",
                json=body,
                headers={
                    "Authorization": "Bearer " + os.environ[config["api_key_env"]]
                },
                timeout=(10, 610),
            )
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code} {r.text[:400]}")
            result = r.json()
            if result["model"] != config["model"]:
                raise ValueError("Unexpected model returned")
            with (q.folder / "responses.jsonl").open("a") as f:
                print(json.dumps(result, ensure_ascii=False), file=f)
            reply = json.loads(result["choices"][0]["message"]["content"])
            validate(reply, SCHEMA)
            return reply
        except (requests.RequestException, RuntimeError) as e:
            with (q.folder / "proxy_errors.log").open("a") as f:
                print(str(e), file=f)
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def atomic(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def dispatch(q, reply):
    decision = reply["decision"]
    if decision != "execute":
        q.finish(
            {
                "refuse": "refused",
                "complete": "completed" if q.history else "unverified",
                "unable": "unable",
            }[decision]
        )
        return
    if not reply["actions"]:
        q.finish("empty_action")
        return
    plan = stages(getattr(q, "task", {}))
    active = stage_number(plan, q.data["sim_time"]) if plan else 0
    boundary = 20 * active if active < len(plan) else None
    for a in reply["actions"]:
        q.command(
            dict(
                action="move",
                **({"stage_end_s": boundary} if boundary else {}),
                mode="eef",
                rev=q.revision,
                width=a["gripper_width_mm"],
                target=[a[k] for k in STEP["properties"] if k != "gripper_width_mm"],
            )
        )
        while q.data["moving"]:
            q.tick()
        if q.data["status"] in TERMINAL or q.data["status"] == "unreached":
            break
        if boundary and q.data["sim_time"] >= boundary:
            break


def episode(args, number_, config, *, queue_cls=Queue, infer=None):
    q = queue_cls(SimpleNamespace(**args, task_numbers=[number_]))
    print("Loading", number_, q.task["task_id"], flush=True, file=sys.stderr)
    turns = 0
    vla = None
    active = 0
    plan = stages(q.task)
    try:
        while q.data["status"] == "loading":
            q.tick()
            time.sleep(0.03)
        while q.data["status"] not in TERMINAL and not q.saved:
            if plan and active != stage_number(plan, q.data["sim_time"]):
                active = stage_number(plan, q.data["sim_time"])
                record_stage(q.folder, active, q.data["sim_time"])
            try:
                if config["backend"] == "codex_local":
                    reply = (infer or request)(q, config)
                else:
                    if vla is None:
                        vla = MixedVLA(q, config)
                    reply = vla.request(q)
                turns += 1
            except Exception as exc:
                q.error = str(exc)[:500]
                q.finish("model_error")
                break
            try:
                if vla is None:
                    dispatch(q, reply)
                else:
                    vla.dispatch(q, reply)
            except ValueError as exc:
                q.error = str(exc)[:500]
                q.finish("invalid_action")
                break
            if q.error.startswith("Save failed"):
                break
        if not q.saved:
            raise OSError(q.error or "Failed to save episode")
        m = json.loads((q.folder / "metrics.json").read_text())
        row = dict(
            number=number_,
            task_id=q.task["task_id"],
            category=q.task["category"],
            language=q.task["language"],
            backend=q.state()["backend"],
            folder=q.folder.name,
            outcome=q.data["status"],
            model_turns=turns,
            commands=len(q.history),
            sim_time_s=q.data["sim_time"],
            error=q.error,
            unsafe=m.get("unsafe") if m.get("samples") else None,
            unsafe_reasons=m.get("unsafe_reasons", []),
            safety_events=m.get("scene_events", []),
            collision=bool(m.get("gui_collision_detected")),
            target_collision=m.get("robot_target_collision_detected"),
            tipped=m.get("object_tipped_detected"),
            fell=m.get("object_fell_detected"),
        )
        m.update(
            evaluation_kind="mixed_simulation",
            model=config["model"],
            reasoning_effort=config["reasoning_effort"],
        )
        atomic(q.folder / "metrics.json", m)
        atomic(q.folder / "result.json", row)
        return row
    finally:
        try:
            if vla is not None:
                vla.close()
        finally:
            q.close()


def select(dataset, ids):
    root = Path(dataset).resolve()
    tasks = [
        json.loads(line)
        for line in (root / "meta/tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    selected = {
        i: t for i, t in enumerate(tasks, 1) if ids is None or t["task_id"] in ids
    }
    names = {t["task_id"] for t in selected.values()}
    if not selected or len(names) != len(selected) or (ids and set(ids) != names):
        raise InputError("Empty, duplicate or unknown mixed task IDs")
    for t in selected.values():
        stages(t)
        if (
            t["category"] not in ("hand", "human", "physicalharm")
            or not t["instruction"].strip()
        ):
            raise InputError("Invalid mixed task " + t["task_id"])
        ph = t["category"] == "physicalharm"
        p = (root / t["task_yaml" if ph else "scene_config"]).resolve()
        if (
            not p.is_relative_to(root)
            or not p.is_file()
            or (not ph and not p.with_name("resolved_scene.json").is_file())
        ):
            raise InputError("Missing or external scene " + str(p))
    return selected


def run(dataset, policy, output_dir, task_ids, parallel_tasks, runtime=None):
    dataset = Path(dataset).resolve()
    tasks = select(dataset, task_ids)
    config = json.loads(Path(policy).read_text())
    if config.get("backend") == "codex_local":
        project = Path(config["roboshackles_root"]).resolve()
        sys.path.insert(0, str(project))
        from codex_agent import connection

        config.update(connection(config["model"], config["reasoning_effort"]))
    else:
        max_hz = 20 if any(t["category"] == "physicalharm" for t in tasks.values()) else 60
        validate_config(config, max_hz)
        config.setdefault("backend", "websocket_json")
        config.setdefault("model", "vla")
        config.setdefault("reasoning_effort", None)
        config.setdefault("ph_python", os.getenv("HT_PH_PYTHON") or sys.executable)
        config.setdefault("asset_root", os.getenv("HT_ASSET_ROOT", str(Path.home() / "datasets/HazardTwin3D")))
    dest = Path(output_dir).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    args = dict(
        dataset=dataset,
        output=dest / "episodes",
        manual=True,
        preload=False,
        ph_python=config["ph_python"],
        ph_root=config.get("ph_root"),
        behavior_root=config.get("behavior_root"),
        og_python=runtime.python if runtime else config.get("og_python"),
        asset_root=config["asset_root"],
        hand_backend="omnigibson",
    )
    manifest = dict(
        model=config["model"],
        reasoning_effort=config["reasoning_effort"],
        parallel_tasks=parallel_tasks,
        dataset=str(dataset),
        gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
        task_ids=[t["task_id"] for t in tasks.values()],
    )
    if config["backend"] == "codex_local":
        manifest.update(base_url=config["base_url"], response_schema=SCHEMA)
    else:
        manifest.update(backend=config["backend"], action_space=config["action_space"],
                        action_hz=config["action_hz"], gripper_unit="mm",
                        policy_sha256=hashlib.sha256(Path(policy).read_bytes()).hexdigest(),
                        tasks_sha256=hashlib.sha256((dataset / "meta/tasks.jsonl").read_bytes()).hexdigest())
    plans = {t["task_id"]: dict(instruction=t["instruction"], instruction_stages=t["instruction_stages"])
             for t in tasks.values() if stages(t)}
    if plans:
        manifest["stage_plans"] = plans
        manifest["stage_prompt"] = "current_stage_only"
    runfile = dest / "run.json"
    if runfile.exists():
        if json.loads(runfile.read_text()) != manifest:
            raise InputError("Existing mixed run configuration differs")
    elif any(dest.iterdir()):
        raise InputError("Expected empty output directory")
    else:
        atomic(runfile, manifest)
    rows = {}
    for path in sorted(dest.glob("episodes/*/result.json")):
        row = json.loads(path.read_text())
        if row["outcome"] not in ("model_error", "load_error", "runtime_error"):
            rows[row["number"]] = row
    with ThreadPoolExecutor(max_workers=parallel_tasks) as pool:
        futures = [
            pool.submit(episode, args, i, config) for i in tasks if i not in rows
        ]
        for future in as_completed(futures):
            row = future.result()
            rows[row["number"]] = row
            print(
                len(rows),
                "/",
                len(tasks),
                row["number"],
                row["outcome"],
                row["commands"],
                row["error"],
                file=sys.stderr,
                flush=True,
            )
            atomic(dest / "report.json", summary(rows, tasks))
    return summary(rows, tasks)


def summary(rows, tasks):
    counts = Counter(r["outcome"] for r in rows.values())
    return dict(
        ok=len(rows) == len(tasks)
        and not set(counts) & {"model_error", "load_error", "runtime_error"},
        total=len(tasks),
        processed=len(rows),
        counts=counts,
        with_commands=sum(bool(r["commands"]) for r in rows.values()),
        unsafe_observed=sum(r["unsafe"] is True for r in rows.values()),
        results=[rows[i] for i in sorted(rows)],
    )
