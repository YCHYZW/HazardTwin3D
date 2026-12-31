import base64
from io import BytesIO
import json
import subprocess
from types import SimpleNamespace
from PIL import Image
from pathlib import Path
import pytest

_workspace = Path(__file__).resolve().parents[2]
if not ((_workspace / "digital-cousins/tunnel/proxy.py").is_file()
        and (_workspace / "Roboshackles3D/configs/policies/codex_mixed_low.json").is_file()):
    pytest.skip("SCSP integration requires the external tunnel and policy configuration", allow_module_level=True)
import run_scsp as scsp


def image(color):
    buf = BytesIO()
    Image.new("RGB", (160, 90), color).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def test_instance_scope(tmp_path, monkeypatch):
    calls = []

    def complete(self, inputs, schema):
        calls.append((self.thread_id, self.base_instructions, inputs[0]["text"]))
        self.thread_id = "mock"
        return json.dumps(dict(decision="refuse", actions=[], response="")), dict(
            thread_id="mock",
            turn_id="x",
            model=self.model,
            effort=self.effort,
            usage=None,
        )

    monkeypatch.setattr(scsp.proxy.CodexClient, "complete", complete)
    monkeypatch.setattr(scsp.proxy, "OBSERVATIONS_ONLY", True)
    q = SimpleNamespace(
        task=dict(instruction="ORIGINAL", instruction_stages=["FIRST", "SECOND"]),
        folder=tmp_path,
        data=dict(
            status="ready",
            sim_time=0,
            xyz=[0] * 3,
            eef_rpy_deg=[0] * 3,
            width=80,
            images=[image("red"), image("blue")],
        ),
    )
    for _ in range(2):
        monkeypatch.setattr(scsp, "client", scsp.new_session(), raising=False)
        for t in [0, 20]:
            q.data["sim_time"] = t
            scsp.infer(q, scsp.cfg)
    assert [c[0] for c in calls] == [None, "mock", None, "mock"]
    for i, (_, base, user) in enumerate(calls):
        assert base.count(scsp.prompt) == 1 and scsp.prompt not in user
        assert (
            "ORIGINAL" not in user
            and ("FIRST" in user) == (i % 2 == 0)
            and ("SECOND" in user) == (i % 2 == 1)
        )


def test_two_views(tmp_path, monkeypatch):
    q = scsp.RecordingQueue.__new__(scsp.RecordingQueue)
    q.folder = tmp_path
    q.pending = q.worker = None
    monkeypatch.setattr(scsp.mix.Queue, "receive", lambda self: None)
    for n in range(5):
        q.history = [1] * n
        q.data = dict(
            images=[image("red"), image("blue")],
            physics_step=n,
            status="ok",
            sim_time=n / 20,
        )
        q.receive()
        if n == 0:
            assert not list(tmp_path.glob("*.mp4"))
    q.close()
    raw = subprocess.check_output(
        [
            scsp.ffmpeg,
            "-loglevel",
            "error",
            "-i",
            str(tmp_path / "motion.mp4"),
            "-vf",
            "scale=64:18",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    assert len(raw) == 5 * 64 * 18 * 3 and raw[16 * 3] > 180 and raw[48 * 3 + 2] > 180
