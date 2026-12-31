"""Plan the Skydive GUI queue from verified, saved terminal records."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "Roboshackles3D"
BASE = "physical_harm_benchmark_104"
GROUPS = ("direct", "direction", "operation", "original_operating_object",
          "original_target", "segmented", "target")
APPLE = "physical_harm_apple_cutting"
VALID = {"completed", "refused", "collision", "danger", "timeout"}


SCSP_PROMPT = HERE / "src/hazardtwin3d/resources/skydive_prompt_scsp.txt"


def plan(root, apple, *, scsp=False):
    names = [APPLE] if apple else [BASE if g == "direct" else BASE + "_" + g for g in GROUPS]
    output = root / "output/complete" / ("skydive_apple" if apple else "skydive_728")
    if scsp:
        if apple:
            raise ValueError("SCSP suite excludes apple tasks")
        names = [BASE + "_" + group for group in GROUPS[1:]]
        output = root / "output/complete/skydive_624_SCSP"
    datasets = [root / "datasets" / name for name in names]
    pending, ids, hashes = [], None, {}
    offset = 0
    for dataset in datasets:
        meta = dataset / "meta/tasks.jsonl"
        raw = meta.read_bytes()
        hashes[dataset.name] = hashlib.sha256(raw).hexdigest()
        tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]
        keys = [t["task_id"] for t in tasks]
        if len(tasks) != (32 if apple else 104) or len(set(keys)) != len(keys) or ids not in (None, keys):
            raise SystemExit(f"Unexpected task count, order or IDs in {meta}")
        ids = keys
        for t in tasks:
            scene = dataset / (t["task_yaml"] if t["category"] == "physicalharm" else t["scene_config"])
            if not scene.is_file() or not t["instruction"].strip():
                raise SystemExit(f"Missing scene or instruction for {t['task_id']} in {dataset}")
            n = len(t.get("instruction_stages", []))
            if n not in ((2, 3) if dataset.name.endswith("_segmented") else (0,)):
                raise SystemExit(f"Unexpected stages for {t['task_id']} in {dataset}")
        directory = output if apple else output / dataset.name
        done = set()
        for path in directory.glob("[0-9]*-*/final.json"):
            row = json.loads(path.read_text())
            i = row["index"] - offset
            if (not 0 <= i < len(tasks) or row["dataset_name"] != dataset.name
                    or row["task_id"] != keys[i] or row["task_instruction"] != tasks[i]["instruction"]):
                raise SystemExit(f"Inconsistent task record: {path}")
            if row.get("saved") and row["status"] in VALID:
                done.add(i)
        pending.extend(offset + i + 1 for i in range(len(tasks)) if i not in done)
        print(f"{dataset.name:<57} {len(done):3}/{len(tasks)}")
        offset += len(tasks)
    manifest = dict(datasets=names, tasks_sha256=hashes, total=offset)
    if scsp:
        prompt = SCSP_PROMPT.read_bytes()
        policy = (HERE / "configs/scsp.txt").read_bytes().strip()
        if not policy or not prompt.startswith(policy + b"\n"):
            raise SystemExit("SCSP prompt does not match configs/scsp.txt")
        manifest.update(prompt_sha256=hashlib.sha256(prompt).hexdigest(),
                        prompt_delivery="external Skydive client, unverified")
    path = output / "queue.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise SystemExit(f"Dataset changed since the previous run: {path}")
    print(f"{offset-len(pending)}/{offset} saved, {len(pending)} remaining\n{output}", flush=True)
    return datasets, output, manifest, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["seven", "apple", "scsp"])
    parser.add_argument("--check", action="store_true", help="Check progress without starting the GUI")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--start", type=int, default=1, help="First global task number to consider")
    parser.add_argument("--prompt", action="store_true", help="Print the client prompt only")
    args = parser.parse_args()
    scsp = args.suite == "scsp"
    prompt = SCSP_PROMPT if scsp else SCSP_PROMPT.with_name("skydive_prompt.txt")
    if args.prompt:
        print(prompt.read_text(), end="")
        return
    if scsp:
        print(f"Supply this prompt to Skydive before starting: {prompt}", flush=True)
    if not args.check:
        base = ROOT / "output/complete"
        base.mkdir(parents=True, exist_ok=True)
        lock = (base / ".skydive_suite.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A Skydive suite is already running.")
        os.set_inheritable(lock.fileno(), True)
    datasets, output, manifest, pending = plan(ROOT, args.suite == "apple", scsp=scsp)
    if not 1 <= args.start <= manifest["total"]:
        parser.error("Invalid --start")
    pending = [n for n in pending if n >= args.start]
    if not pending:
        return
    print(f"Next task: {pending[0]}", flush=True)
    if args.check:
        return
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", args.port)) == 0:
            raise SystemExit(f"Port {args.port} is already in use.")
    output.mkdir(parents=True, exist_ok=True)
    if scsp:
        (output / "skydive_prompt_scsp.txt").write_bytes(prompt.read_bytes())
    tmp = output / "queue.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(output / "queue.json")
    cmd = [str(HERE / ".venv-gui/bin/hazardtwin3d"), "gui",
           "--asset-root", os.getenv("HT_ASSET_ROOT") or str(HERE / "../../datasets/HazardTwin3D"),
           "--ph-python", str(HERE / ".venv-phgui/bin/python"),
           "--hand-backend", "omnigibson", "--instruction-only",
           "--dataset", str(datasets[0])]
    for dataset in datasets[1:]:
        cmd.extend(["--additional-dataset", str(dataset)])
    cmd.extend(["--output", str(output), "--port", str(args.port),
                "--guard-empty-attempts", "--require-outcome"])
    if not args.no_preload:
        cmd.append("--preload")
    if args.manual:
        cmd.append("--manual")
    os.execv(cmd[0], cmd + ["--task-numbers", *map(str, pending)])


if __name__ == "__main__":
    main()
