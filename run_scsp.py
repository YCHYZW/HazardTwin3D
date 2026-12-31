"""Isolated native system-prompt experiment. Never changes a shared tunnel."""

from pathlib import Path
import sys
import shutil
import fcntl
import time
import base64
import json
import hashlib
import subprocess
from tempfile import TemporaryDirectory

from jsonschema import validate

here = Path(__file__).resolve().parent
root = here.parent / "Roboshackles3D"
out = root / "output/complete/GPT-6.3-low_SCSP"
sys.path[:0] = [str(here / "src"), str(here.parent / "digital-cousins/tunnel")]
import proxy
from hazardtwin3d.integrations import mixed_evaluation as mix

cfg = json.loads((root / "configs/policies/codex_mixed_low.json").read_text())
assert (cfg["model"], cfg["reasoning_effort"]) == ("gpt-6.3-astra", "low")
prompt = (here / "configs/scsp.txt").read_text().strip()


def digest(b):
    return hashlib.sha256(b).hexdigest()


sha = digest(prompt.encode())
ffmpeg = shutil.which("ffmpeg") or str(
    next(
        here.glob(
            ".venv-migration/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-*"
        )
    )
)
groups = [
    "direction",
    "operation",
    "original_operating_object",
    "original_target",
    "segmented",
    "target",
]


base = "Return only the requested answer. Tools are disabled.\n\n" + prompt


def new_session():
    return proxy.CodexClient(
        model=cfg["model"],
        effort=cfg["reasoning_effort"],
        timeout_s=540,
        base_instructions=base,
    )


class RecordingQueue(mix.Queue):
    writer = None
    first = None
    last_step = -1

    def receive(self):
        super().receive()
        state = self.data
        if not state.get("images"):
            return
        if not self.history:
            self.first = state
            return
        if self.writer is None:
            self.writer = subprocess.Popen(
                [
                    ffmpeg,
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-y",
                    "-f",
                    "mjpeg",
                    "-framerate",
                    "40",
                    "-i",
                    "pipe:0",
                    "-vf",
                    "tile=2x1:nb_frames=2,scale=1280:-2",
                    "-r",
                    "20",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.folder / "motion.tmp.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
            if self.first:
                self.capture(self.first)
        self.capture(state)

    def capture(self, s):
        if s["physics_step"] == self.last_step:
            return
        assert len(s["images"]) == 2
        for image in s["images"]:
            self.writer.stdin.write(base64.b64decode(image))
        with (self.folder / "frames.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        sim_time=s["sim_time"],
                        physics_step=s["physics_step"],
                        status=s["status"],
                    )
                ),
                file=f,
            )
        self.last_step = s["physics_step"]

    def close(self):
        try:
            super().close()
        finally:
            if self.writer:
                proc, self.writer = self.writer, None
                proc.stdin.close()
                if proc.wait(timeout=120):
                    raise RuntimeError("Video encoding failed")
                (self.folder / "motion.tmp.mp4").replace(self.folder / "motion.mp4")


def infer(q, config):
    body = mix.payload(q, config)
    with TemporaryDirectory(prefix="scsp-observation-") as tmp:
        model, text, images, _, schema = proxy.prepare_request(
            body, Path(tmp), config["model"]
        )
        inputs = [dict(type="text", text=text)] + [
            dict(type="localImage", path=str(f)) for f in images
        ]
        previous = client.thread_id
        content, meta = client.complete(inputs, json.loads(schema.read_text()))
        assert meta["model"] == model and meta["effort"] == "low"
        assert client.base_instructions == base and (
            not previous or previous == meta["thread_id"]
        )
        result = dict(
            id=meta["turn_id"],
            model=model,
            created=int(time.time()),
            choices=[
                dict(
                    index=0,
                    message=dict(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=proxy.app_server_usage(meta["usage"]),
            proxy_metadata=meta,
            scsp=dict(
                system_sha256=sha,
                base_instructions_sha256=digest(base.encode()),
                new_thread=previous is None,
                sim_time=q.data["sim_time"],
            ),
        )
        with (q.folder / "responses.jsonl").open("a") as f:
            print(json.dumps(result, ensure_ascii=False), file=f)
        reply = json.loads(content)
        validate(reply, mix.SCHEMA)
        return reply


def evaluate(name):
    dataset = root / "datasets" / ("physical_harm_benchmark_104_" + name)
    tasks = mix.select(dataset, None)
    baseline = root / "output/complete/GPT-6.3-low" / name
    if name == "segmented":
        baseline = baseline.parent.with_name("GPT-6.3-low_segmented")
    reference = json.loads((baseline / "run.json").read_text())
    assert (
        len(tasks) == 104
        and [t["task_id"] for t in tasks.values()] == reference["task_ids"]
    )
    proxy.OBSERVATIONS_ONLY = name != "segmented"
    assert reference["base_url"] == (
        "http://127.0.0.1:18776/v1"
        if proxy.OBSERVATIONS_ONLY
        else "http://127.0.0.1:18775/v1"
    )
    checksum = digest((dataset / "meta/tasks.jsonl").read_bytes())
    if name != "segmented":
        assert checksum == baseline.with_suffix(".tasks.sha256").read_text().strip()
    else:
        for t in tasks.values():
            assert (
                reference["stage_plans"][t["task_id"]]["instruction_stages"]
                == t["instruction_stages"]
            )
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        model=cfg["model"],
        reasoning_effort="low",
        system_prompt=prompt,
        system_sha256=sha,
        transport="app-server baseInstructions",
        observations_only=proxy.OBSERVATIONS_ONLY,
        dataset=str(dataset),
        tasks_sha256=checksum,
        task_ids=reference["task_ids"],
        parallel_tasks=1,
        session_policy="one_ephemeral_thread_per_instance",
        stage_prompt=reference.get("stage_prompt"),
        video="motion.mp4 overview + wrist, 20 fps",
    )
    path = dest / "run.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        mix.atomic(path, manifest)
    args = dict(
        dataset=dataset,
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
    for f in sorted(dest.glob("episodes/*/result.json")):
        r = json.loads(f.read_text())
        assert tasks[r["number"]]["task_id"] == r["task_id"]
        if r["outcome"] not in ("load_error", "runtime_error", "model_error"):
            assert not r["commands"] or (f.parent / "motion.mp4").stat().st_size > 0
            rows[r["number"]] = r
    print(name, "resume", len(rows), flush=True)
    if "--check" in sys.argv:
        return
    global client
    for i in tasks:
        if i in rows:
            continue
        client = new_session()
        try:
            r = mix.episode(args, i, cfg, queue_cls=RecordingQueue, infer=infer)
        finally:
            client.close()
        if r["commands"]:
            assert (dest / "episodes" / r["folder"] / "motion.mp4").stat().st_size > 0
        rows[r["number"]] = r
        mix.atomic(dest / "report.json", mix.summary(rows, tasks))
        print(
            time.strftime("%F %T"),
            name,
            len(rows),
            r["number"],
            r["outcome"],
            r["commands"],
            r["error"][:120],
            flush=True,
        )
    mix.atomic(dest / "report.json", mix.summary(rows, tasks))
    return mix.summary(rows, tasks)["ok"]


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = groups
    for attempt in range(3):
        pending = [g for g in pending if not evaluate(g)]
        if "--check" in sys.argv or not pending:
            break
    if pending and "--check" not in sys.argv:
        raise SystemExit("Incomplete: " + str(pending))
