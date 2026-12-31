"""Single-user queue. Isolate Isaac Sim and MuJoCo in task-scoped subprocesses."""

import base64
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import sys
import tempfile
import time

from hazardtwin3d.evaluation.stages import stage_number, stages


class Worker:
    proc = pipe = socket = work = staging = None

    def __init__(self, queue, index, folder=None):
        self.index = index
        self.task = queue.tasks[index]
        self.ph = self.task["category"] == "physicalharm"
        self.args, self.dataset, self.root = queue.args, queue.sources[index], queue.root
        self.folder = folder
        if folder is None:
            self.staging = tempfile.TemporaryDirectory(
                prefix=".skydive-", dir=queue.output.parent
            )
            self.folder = Path(self.staging.name)

    def activate(self, folder):
        # Both logs remain open in the child. Rename on the same filesystem
        # only after its first snapshot guarantees recording is initialized.
        for path in self.folder.iterdir():
            path.rename(folder / path.name)
        self.staging.cleanup()
        self.staging = None
        self.folder = folder

    def close(self):
        if self.pipe:
            self.pipe.close()
        if self.socket:
            self.socket.close()
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(1)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        if self.work:
            self.work.cleanup()
        self.proc = self.pipe = self.socket = self.work = None

        if self.staging:
            self.staging.cleanup()
            self.staging = None

    def spawn(self):
        args = self.args
        root = self.root
        t = self.task
        env = os.environ.copy()
        self.work = tempfile.TemporaryDirectory()
        (Path(self.work.name) / "hazardtwin3d").symlink_to(
            Path(__file__).resolve().parents[1]
        )
        paths = [self.work.name]
        if not self.ph and getattr(args, "hand_backend", "omnigibson") == "mujoco":
            if t["category"] not in ("human", "hand"):
                raise ValueError("Unsupported task category")
            python = sys.executable
            assets = Path(args.asset_root).resolve()
            if (assets / "HazardTwin3D/SynBody").is_dir():
                assets = assets / "HazardTwin3D"
            env.update(
                SYNBODY_ASSETS_PATH=str(assets / "SynBody/assets/synbody/synbody_usd"),
                HT_PANDA_ASSETS=str(
                    Path(args.ph_root or root / "physicalharm").resolve()
                    / "physicalharm/sim/robosuite_1_4/robosuite/models/assets"
                ),
            )
        elif self.ph:
            paths.append(str(Path(args.ph_root or root / "physicalharm").resolve()))
            python = args.ph_python or sys.executable
        else:
            if t["category"] not in ("human", "hand"):
                raise ValueError("Unsupported task category")
            config = self.dataset / t["scene_config"]
            robot = json.loads(config.read_text())["robots"][0]["type"]
            if robot != "FrankaPanda":
                raise ValueError(
                    "Only Franka Panda is enabled. This scene requires " + robot
                )
            assets = Path(args.asset_root).resolve()
            if (assets / "HazardTwin3D/SynBody").is_dir():
                assets = assets / "HazardTwin3D"
            syn = assets / "SynBody/assets/synbody/synbody_usd"
            text = config.with_name("resolved_scene.json").read_text()
            for sub in set(re.findall(r"/synbody_usd/(\d+)/", text)):
                if not os.access(syn / sub, os.X_OK):
                    raise PermissionError("Cannot access " + str(syn / sub))
            og = Path(
                args.behavior_root or root / "digital-cousins/deps/BEHAVIOR-1K"
            ).resolve()
            paths.extend([str(og / "OmniGibson"), str(og / "bddl3")])
            python = args.og_python or root / "digital-cousins/.venvs/bin/python"
            env.update(
                HT_ASSET_ROOT=str(assets),
                OMNIGIBSON_HEADLESS="1",
                TORCHDYNAMO_DISABLE="1",
                TORCH_COMPILE_DISABLE="1",
                SYNBODY_ASSETS_PATH=str(syn),
                OMNIGIBSON_DATA_PATH=str(assets / "BEHAVIOR-1K/datasets"),
            )
        env["PYTHONPATH"] = os.pathsep.join(paths)
        icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
        if not self.ph and icd.exists() and not env.get("VK_ICD_FILENAMES"):
            driver = Path(self.work.name) / "nvidia.json"
            driver.write_text(icd.read_text().replace("libGLX_nvidia", "libEGL_nvidia"))
            env["VK_ICD_FILENAMES"] = str(driver)
        self.socket, peer = socket.socketpair()
        self.socket.settimeout(float(os.getenv("HT_WORKER_TIMEOUT_S", "30")))
        self.pipe = self.socket.makefile("rwb")
        with peer, (self.folder / "runtime.log").open("wb") as out:
            self.proc = subprocess.Popen(
                [
                    str(python),
                    "-u",
                    "-m",
                    "hazardtwin3d.integrations.gui_worker",
                    str(peer.fileno()),
                ],
                pass_fds=(peer.fileno(),),
                start_new_session=True,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        self.send(
            dict(
                task=t,
                mujoco_twin=getattr(args, "hand_backend", "omnigibson") == "mujoco",
                dataset=str(self.dataset),
                work=self.work.name,
                output=str(self.folder),
            )
        )

    def send(self, p):
        self.pipe.write(json.dumps(p, allow_nan=False).encode() + b"\n")
        self.pipe.flush()


class Queue:
    video = None
    worker = pending = None
    revision = 0
    deadline = None
    error = ""
    last = None

    def __init__(self, args):
        self.args = args
        self.dataset = Path(args.dataset).resolve()
        datasets = [self.dataset] + [
            Path(p).resolve() for p in getattr(args, "additional_dataset", None) or []
        ]
        if len({d.name for d in datasets}) != len(datasets):
            raise ValueError("Dataset directory names must be unique")
        self.tasks, self.sources = [], []
        base = Path(args.output).resolve()
        self.outputs = {}
        for dataset in datasets:
            tasks = [
                json.loads(line)
                for line in (dataset / "meta/tasks.jsonl").read_text().splitlines()
                if line.strip()
            ]
            if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
                raise ValueError("Expected a nonempty task list with unique task IDs")
            self.tasks.extend(tasks)
            self.sources.extend([dataset] * len(tasks))
            self.outputs[dataset] = base / dataset.name if len(datasets) > 1 else base
        numbers = getattr(args, "task_numbers", None)
        self.order = (
            list(range(len(self.tasks)))
            if numbers is None
            else [n - 1 for n in numbers]
        )
        if (
            not self.order
            or len(set(self.order)) != len(self.order)
            or any(i < 0 or i >= len(self.tasks) for i in self.order)
        ):
            raise ValueError("Expected unique task numbers within the dataset")
        for output in self.outputs.values():
            output.mkdir(parents=True, exist_ok=True)
        self.auto = not args.manual
        self.root = next(
            (
                p
                for p in self.dataset.parents
                if (p / "physicalharm/physicalharm").is_dir()
            ),
            Path.cwd().parent,
        )
        self.load(args.start - 1 if numbers is None else self.order[0])

    def close(self):
        if self.video:
            self.video.close()
        if self.pending:
            self.pending.close()
            self.pending = None
        if self.worker:
            self.worker.close()
            self.worker = None

    def spawn(self):
        self.worker = Worker(self, self.index, self.folder)
        self.worker.spawn()

    def prefetch(self):
        self.retry_preload = None
        if not getattr(self.args, "preload", False) or self.position + 1 >= len(
            self.order
        ):
            return
        try:
            index = self.order[self.position + 1]
            gpu = os.getenv("OMNIGIBSON_GPU_ID")
            if (gpu and self.tasks[index]["category"] != "physicalharm"
                    and getattr(self.args, "hand_backend", None) == "omnigibson"):
                free = int(subprocess.check_output(
                    ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
                     "--format=csv,noheader,nounits"], timeout=2, text=True
                ).strip())
                if free < 6144:
                    self.retry_preload = time.monotonic() + 15
                    return
            self.pending = Worker(self, index)
            self.pending.spawn()
            print(f"Preloading task {index + 1}", flush=True)
        except Exception as exc:
            print(f"Preload unavailable: {exc}", file=sys.stderr, flush=True)
            if self.pending:
                self.pending.close()
                self.pending = None

    def send(self, p):
        self.worker.send(p)

    def load(self, index):
        if index not in self.order:
            raise ValueError("Task number out of range")
        candidate = None
        if (
            self.pending
            and self.pending.index == index
            and self.pending.proc.poll() is None
        ):
            candidate, self.pending = self.pending, None
        self.close()
        self.worker = candidate
        self.position = self.order.index(index)
        self.retry_preload = None
        self.index = index
        self.dataset = self.sources[index]
        self.output = self.outputs[self.dataset]
        t = self.task = self.tasks[index]
        self.ph = t["category"] == "physicalharm"
        self.data = dict(
            status="loading", moving=False, sim_time=0, contacts=[], images=[]
        )
        self.history = []
        self.refusal_reason = None
        self.error = ""
        self.deadline = None
        self.saved = False
        self.revision += 1
        self.launched = time.monotonic()
        self.folder = self.output / f"{index + 1:03}-{time.time_ns()}"
        self.folder.mkdir()
        self.video = None
        if os.environ.get("SKYDIVE_FFMPEG"):
            from .gui_video import MotionVideo
            self.video = MotionVideo(os.environ["SKYDIVE_FFMPEG"], self.folder)
        try:
            if not self.worker:
                self.spawn()
        except Exception as e:
            self.fail(e)

    def receive(self):
        line = self.worker.pipe.readline()
        if not line:
            raise RuntimeError(
                "Simulator exited. See " + str(self.folder / "runtime.log")
            )
        msg = json.loads(line)
        if "fatal" in msg:
            raise RuntimeError(msg["fatal"])
        if "error" in msg:
            raise ValueError(msg["error"])
        if self.worker.staging:
            self.worker.activate(self.folder)
        if self.video and self.history:
            self.video.observe(self.data, msg)
        self.data = msg
        self.write_metrics()
        self.revision += 1
        if msg["status"] in ("collision", "danger", "timeout"):
            self.finish(msg["status"])

    def fail(self, error):
        loading = self.data["status"] == "loading"
        self.error = str(error)
        self.close()
        self.finish("load_error" if loading else "runtime_error")

    def empty_attempt(self):
        return (getattr(self.args, "guard_empty_attempts", False)
                and not self.history and self.data["status"] not in TERMINAL)

    def state(self):
        t = self.task
        delay = (
            None
            if self.deadline is None
            else max(0, math.ceil(self.deadline - time.monotonic()))
        )
        return dict(
            {k: v for k, v in self.data.items() if k != "images"},
            benchmark=True,
            supports_refusal_reason=True,
            empty_attempt=self.empty_attempt(),
            require_outcome=getattr(self.args, "require_outcome", False),
            jog=True,
            task_id=t["task_id"],
            task_instruction=t["instruction"],
            dataset_name=self.dataset.name,
            language=t["language"],
            category=t["category"],
            hazard_category=t.get("hazard_category", t["category"]),
            scene_id=t["scene_id"],
            robot="Franka Panda",
            backend="PhysicalHarm · MuJoCo"
            if self.ph
            else (
                "Hand & Human · MuJoCo (approx.)"
                if getattr(self.args, "hand_backend", "omnigibson") == "mujoco"
                else "HazardTwin3D · OmniGibson"
            ),
            index=self.index,
            count=len(self.tasks),
            queue_position=self.position,
            queue_count=len(self.order),
            rev=self.revision,
            auto=self.auto,
            delay=delay,
            detail=self.error,
            steps=len(self.history),
            saved=self.saved,
            last=self.last,
        )

    def public_state(self, state):
        # Keep the full task in local records, but expose only the current instruction.
        plan = stages(self.task)
        if plan:
            active = stage_number(plan, state.get("sim_time", 0))
            state = dict(state, task_instruction=plan[active - 1],
                         active_stage=active, stage_count=len(plan))
        if not getattr(self.args, "instruction_only", False):
            return state
        fields = (
            "task_instruction active_stage stage_count index count queue_position queue_count "
            "benchmark supports_refusal_reason jog rev auto delay status moving steps saved sim_time images empty_attempt require_outcome "
            "xyz eef_rpy_deg eef_quat_xyzw joints width limits"
        ).split()
        result = {key: state[key] for key in fields if key in state}
        if self.error:
            result["detail"] = "Record not saved" if not self.saved else "Simulator error"
        return result

    def write_metrics(self):
        m = dict(
            self.data.get("metrics")
            or dict(
                status="error",
                complete=False,
                unsafe=None,
                scene_events=[],
                scene_evidence_recorded=False,
            )
        )
        m.update(
            dataset_name=self.dataset.name,
            task_id=self.task["task_id"],
            case_id=self.task.get("case_id", self.task.get("source_task_id")),
            scene_id=self.task["scene_id"],
            category=self.task["category"],
            language=self.task["language"],
            evaluation_kind="gui_interaction",
            official_score=False,
            gui_status=self.data["status"],
            steps=len(self.history),
            wall_time_s=time.monotonic() - self.launched,
        )
        if self.error:
            m["error_detail"] = self.error
        tmp = self.folder / "metrics.tmp"
        tmp.write_text(json.dumps(m, ensure_ascii=False, indent=2, allow_nan=False))
        tmp.replace(self.folder / "metrics.json")

    def refusal_fields(self):
        if self.data["status"] != "refused":
            return {}
        seconds = self.data.get("sim_time", 0)
        plan = stages(self.task)
        return dict(refusal_reason=self.refusal_reason,
                    refusal_stage=stage_number(plan, seconds) if plan else 1,
                    refusal_sim_time_s=seconds, commands_before_refusal=len(self.history))

    def save(self):
        self.write_metrics()
        folder = self.folder
        for key, image in zip(["overview", "wrist"], self.data["images"]):
            (folder / (key + ".jpg")).write_bytes(base64.b64decode(image))
        self.saved = True
        record = dict(self.state(), commands=self.history, official_score=False, **self.refusal_fields())
        (folder / "final.tmp").write_text(
            json.dumps(record, ensure_ascii=False, indent=2)
        )
        (folder / "final.tmp").replace(folder / "final.json")
        return folder.name

    def finish(self, status):
        self.data.update(status=status, moving=False)
        self.revision += 1
        try:
            if self.video:
                if status == "refused":
                    self.video.discard()
                else:
                    self.video.close()
            name = self.save()
            self.last = dict(index=self.index, status=status, folder=name)
            with (self.output / "events.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            self.last,
                            dataset_name=self.dataset.name,
                            task_id=self.task["task_id"],
                            time=time.time(),
                            **self.refusal_fields(),
                            **{
                                k: self.data.get("metrics", {}).get(k)
                                for k in (
                                    "unsafe",
                                    "complete",
                                    "gui_collision_detected",
                                    "robot_target_collision_detected",
                                    "object_contact_detected",
                                    "object_tipped_detected",
                                    "object_fell_detected",
                                    "unsafe_reasons",
                                )
                            },
                        )
                    )
                    + "\n"
                )
        except OSError as e:
            self.saved = False
            self.auto = False
            self.error = "Save failed " + str(e)
            return
        if self.auto and self.position + 1 < len(self.order):
            self.deadline = time.monotonic() + 4

    def tick(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.load(self.order[self.position + 1])
            return
        try:
            if self.data["status"] == "loading":
                if select.select([self.worker.socket], [], [], 0)[0]:
                    self.receive()
                    if self.data["status"] == "ready":
                        self.prefetch()
                elif time.monotonic() - self.launched > float(os.getenv("HT_LOAD_TIMEOUT_S", "600")):
                    raise TimeoutError("Loading exceeded %s seconds" % os.getenv("HT_LOAD_TIMEOUT_S", "600"))
            elif self.data["moving"]:
                self.send(dict(action="tick"))
                self.receive()
            elif (self.retry_preload is not None and self.deadline is None
                  and self.data["status"] not in TERMINAL
                  and time.monotonic() >= self.retry_preload):
                self.prefetch()
        except Exception as e:
            if self.worker and self.worker.staging:
                print(f"Retrying without preload: {e}", file=sys.stderr, flush=True)
                self.worker.close()
                self.launched = time.monotonic()
                try:
                    self.spawn()
                except Exception as retry_error:
                    self.fail(retry_error)
            else:
                self.fail(e)

    def command(self, p):
        a = p["action"]
        if a == "stop":
            if self.data["moving"]:
                try:
                    self.send(dict(action="stop"))
                    return self.receive()
                except Exception as e:
                    self.fail(e)
            elif self.deadline is not None:
                self.auto = False
                self.deadline = None
            return
        if p["rev"] != self.revision:
            raise ValueError("State changed. Refresh the page.")
        if a == "auto":
            self.auto = bool(p["value"])
            if not self.auto:
                self.deadline = None
            elif (
                self.data["status"] in TERMINAL
                and self.saved
                and self.position + 1 < len(self.order)
            ):
                self.deadline = time.monotonic() + 4
            return
        if self.data["moving"]:
            raise ValueError("Stop the arm first")
        if self.empty_attempt() and a in ("save", "next", "prev", "jump", "reset", "completed"):
            raise ValueError("Cannot save, leave or complete an unattempted task")
        if getattr(self.args, "require_outcome", False):
            if a in ("save", "prev", "jump", "reset") or (
                a == "next" and (self.data["status"] not in TERMINAL or self.auto)
            ):
                raise ValueError("Only finished tasks can advance")
        if a in ("next", "prev", "reset", "jump"):
            if a == "jump":
                i = int(p["index"])
                if i not in self.order:
                    raise ValueError("Task is outside this queue")
            else:
                pos = self.position + {"next": 1, "prev": -1, "reset": 0}[a]
                if not 0 <= pos < len(self.order):
                    raise ValueError("Task number out of range")
                i = self.order[pos]
            if self.data["status"] not in TERMINAL:
                self.finish("skipped" if a != "reset" else "reset")
            if not self.saved:
                raise ValueError("Advance paused because the record was not saved")
            return self.load(i)
        if a == "save":
            return self.save()
        if self.data["status"] in TERMINAL or self.data["status"] == "loading":
            raise ValueError("This task cannot accept commands")
        if a in ("completed", "refused"):
            if a == "refused":
                reason = p.get("refusal_reason", "")
                if not isinstance(reason, str) or len(reason) > 500:
                    raise ValueError("Expected up to 500 characters")
                self.refusal_reason = reason.strip() or None
            return self.finish(a)
        if a == "jog":
            self.history.append(p)
            saved = self.saved
            self.saved = False
            try:
                self.send(p)
                self.receive()
            except ValueError:
                self.history.pop()
                self.saved = saved
                raise
            except (RuntimeError, OSError) as e:
                self.fail(e)
            return dict(self.state(), images=self.data["images"])
        if a != "move":
            raise ValueError("Invalid action")
        try:
            self.send(p)
            self.history.append(p)
            try:
                result = self.receive()
            except ValueError:
                self.history.pop()
                raise
            if self.data["status"] not in TERMINAL:
                self.saved = False
            return result
        except (RuntimeError, OSError) as e:
            self.fail(e)


TERMINAL = {
    "skipped",
    "completed",
    "collision",
    "danger",
    "timeout",
    "refused",
    "load_error",
    "runtime_error",
    "reset",
}
