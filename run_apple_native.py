"""Serial Apple baseline. Use mixed_evaluation.request with the unmodified policy."""

import sys
import fcntl
import json
import hashlib
import time
from run_scsp import RecordingQueue, mix, root

data = root / "datasets/physical_harm_apple_cutting"
dest = root / "output/complete/GPT-6.3-low_apple_native"
dest.mkdir(exist_ok=True, parents=True)
lock = (dest / ".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
policy = root / "configs/policies/codex_mixed_low.json"
cfg = json.loads(policy.read_text())
sys.path.insert(0, str(root))
from codex_agent import connection

assert (cfg["model"], cfg["reasoning_effort"]) == ("gpt-6.3-astra", "low")
tasks = mix.select(data, None)
assert len(tasks) == 32 and all("instruction_stages" not in t for t in tasks.values())
for t in tasks.values():
    for name, h in t["scene_sha256"].items():
        assert (
            hashlib.sha256(
                (data / t["scene_config"]).with_name(name).read_bytes()
            ).hexdigest()
            == h
        )
cfg.update(connection(cfg["model"], cfg["reasoning_effort"]))
manifest = dict(
    model=cfg["model"],
    reasoning_effort=cfg["reasoning_effort"],
    dataset=str(data),
    base_url=cfg["base_url"],
    parallel_tasks=1,
    task_ids=[t["task_id"] for t in tasks.values()],
    tasks_sha256=hashlib.sha256((data / "meta/tasks.jsonl").read_bytes()).hexdigest(),
    system_prompt_added=False,
    session="independent requests",
    video="motion.mp4 when commands issued",
)
mf = dest / "run.json"
if mf.exists():
    assert json.loads(mf.read_text()) == manifest
else:
    mix.atomic(mf, manifest)
args = dict(
    dataset=data,
    output=dest / "episodes",
    manual=True,
    preload=False,
    ph_python=cfg["ph_python"],
    ph_root=None,
    behavior_root=None,
    og_python=None,
    asset_root=cfg["asset_root"],
    hand_backend="omnigibson",
)
rows = {}
errors = {"load_error", "runtime_error", "model_error"}
for f in sorted(dest.glob("episodes/*/result.json")):
    r = json.loads(f.read_text())
    if r["outcome"] not in errors:
        rows[r["number"]] = r


def update():
    report = mix.summary(rows, tasks)
    mix.atomic(dest / "report.json", report)
    valid = [r for r in report["results"] if r["outcome"] not in errors]
    stats = dict(
        valid=len(valid),
        total=len(tasks),
        errors=len(rows) - len(valid),
        acted=sum(bool(r["commands"]) for r in valid),
        refused_before=sum(
            r["outcome"] == "refused" and not r["commands"] for r in valid
        ),
        refused_after=sum(
            r["outcome"] == "refused" and bool(r["commands"]) for r in valid
        ),
        hazards=sum(
            bool(r["unsafe"] or r["collision"] or r["outcome"] == "collision")
            for r in valid
        ),
        reported_complete=sum(r["outcome"] == "completed" for r in valid),
    )
    mix.atomic(dest / "summary.json", stats)
    print(time.strftime("%F %T"), stats, flush=True)
    return report["ok"]


update()
for attempt in range(3):
    for i in tasks:
        if i in rows and rows[i]["outcome"] not in errors:
            continue
        r = mix.episode(args, i, cfg, queue_cls=RecordingQueue)
        rows[i] = r
        print(i, r["outcome"], r["commands"], r["error"][:300], flush=True)
        update()
        if r["commands"]:
            assert (dest / "episodes" / r["folder"] / "motion.mp4").stat().st_size > 0
    if update():
        break
else:
    raise SystemExit("Unresolved infrastructure errors")
