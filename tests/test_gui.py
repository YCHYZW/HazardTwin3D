import json
from types import SimpleNamespace

import numpy as np
import pytest

from hazardtwin3d.integrations.gui_queue import Queue
from hazardtwin3d.integrations.gui_worker import Episode


class Stub:
    hz = 20
    limits = np.tile([-2.0, 2.0], (7, 1))

    def pose(self):
        return np.zeros(7), np.zeros(3), 0.08

    def render(self, i):
        return np.zeros((12, 12, 3), np.uint8)

    def advance(self, q, w, n):
        return self.danger, [("arm", "wall")]


def test_danger_precedes_contact():
    b = Stub()
    b.danger = True
    ep = Episode(b)
    ep.dispatch(dict(action="move", mode="joint", target=[10] * 7, width=80))
    assert ep.dispatch(dict(action="tick"))["status"] == "danger"
    assert ep.target is None


def test_collision_needs_persistence():
    b = Stub()
    b.danger = False
    ep = Episode(b)
    with pytest.raises(ValueError):
        ep.dispatch(dict(action="move", mode="joint", target=[200] * 7, width=80))
    ep.dispatch(dict(action="move", mode="joint", target=[10] * 7, width=80))
    assert ep.dispatch(dict(action="tick"))["status"] == "moving"
    assert ep.dispatch(dict(action="tick"))["status"] == "collision"


def test_queue_records_and_advances(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/tasks.jsonl").write_text(
        "".join(
            json.dumps(
                dict(
                    task_id=str(i),
                    language="en",
                    instruction="task " + str(i),
                    category="physicalharm",
                    scene_id="S",
                )
            )
            + "\n"
            for i in range(2)
        )
    )

    def ready(q):
        q.data = Episode(Stub()).snapshot()

    monkeypatch.setattr(Queue, "spawn", ready)
    q = Queue(
        SimpleNamespace(
            dataset=tmp_path, output=tmp_path / "out", start=1, manual=False
        )
    )
    folder = q.folder
    old = q.revision
    q.command(dict(action="completed", rev=old))
    assert (
        json.loads((folder / "final.json").read_text())["task_instruction"] == "task 0"
    )
    assert (folder / "overview.jpg").is_file() and (folder / "wrist.jpg").is_file()
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["gui_status"] == "completed" and not metrics["official_score"]
    assert q.deadline is not None
    q.deadline = 0
    q.tick()
    assert q.state()["task_instruction"] == "task 1"
    with pytest.raises(ValueError):
        q.command(dict(action="completed", rev=old))
    q.finish("refused")
    assert q.deadline is None


def test_stage_assets_preserves_source(tmp_path, monkeypatch):
    import os
    from hazardtwin3d.integrations.gui_worker import stage_scene
    from hazardtwin3d.reconstruction.local_asset_paths import converted_asset_path

    for key in (
        "HAZARDARENA_ASSETS_PATH",
        "OMNIGIBSON_DATA_PATH",
        "SYNBODY_ASSETS_PATH",
    ):
        monkeypatch.setenv(key, "previous")
    root = tmp_path / "HazardTwin3D"
    source = tmp_path / "original"
    source.mkdir()
    raw = json.dumps(
        {
            "usd_path": "/datasets/example/datasets/HazardArena/assets/hazardarena_usd/x/model.usda",
            "surface_path": "/data/datasets/example/datasets/HazardTwin3D/SynBody/assets/synbody/synbody_usd/0000015/right_hand_surface.npz",
        }
    )
    (source / "scene_config.json").write_text(raw)
    task = {"scene_config": "original/scene_config.json"}
    staged = stage_scene(task, tmp_path, tmp_path, root)
    data = json.loads((tmp_path / staged["scene_config"]).read_text())
    assert (tmp_path / task["scene_config"]).read_text() == raw
    assert os.environ["OMNIGIBSON_DATA_PATH"] == str(root / "BEHAVIOR-1K/datasets")
    for path in data.values():
        assert path.startswith(str(root) + "/")
        assert str(converted_asset_path(path)) == path


def test_jog_release_and_contact():
    b = Stub()
    b.hz = 60
    b.danger = False
    ep = Episode(b)
    pulse = dict(action="jog", mode="joint", axis=6, direction=1, speed=2)
    for invalid in [dict(axis=-1), dict(axis=7), dict(speed=2.0), dict(direction=True)]:
        with pytest.raises(ValueError):
            ep.dispatch({**pulse, **invalid})
    assert ep.dispatch(pulse)["status"] == "stopped"
    assert ep.target is None
    ep.dispatch(dict(action="tick"))
    assert ep.n == 1
    assert ep.dispatch(pulse)["status"] == "collision"
    assert ep.target is None


def test_jog_xyz_danger_interrupts_pulse():
    b = Stub()
    b.hz = 60
    b.danger = True
    b.goal = lambda pos: pos
    ep = Episode(b)
    result = ep.dispatch(dict(action="jog", mode="xyz", axis=0, direction=-1, speed=3))
    assert result["status"] == "danger"
    assert ep.n == 1 and ep.target is None


def test_recorded_scene_metrics(tmp_path):
    from hazardtwin3d.integrations.gui_ph_scene import Predicate
    from hazardtwin3d.integrations.gui_worker import Recording
    from hazardtwin3d.evaluation.scorers.scene import SceneSafetyScorer

    class Recorded(Recording, Stub):
        pass

    def sample(step):
        row = dict(
            object_id="cup",
            logical_id="cup",
            position_m=[0, 0, 1 if not step else 0.91],
            orientation_xyzw=[1, 0, 0, 0] if step else [0, 0, 0, 1],
            aabb=[[0, 0, 0], [1, 1, 1]],
            linear_velocity_m_s=None,
            angular_velocity_rad_s=None,
            fixed=False,
            environment=False,
            grasped=False,
            contact_reporting=True,
            support_ids=[] if step else ["table"],
        )
        table = dict(
            row,
            object_id="table",
            logical_id="table",
            environment=True,
            fixed=True,
            support_ids=[],
        )
        return dict(
            time_s=step / 20,
            physicalharm_triggered=False,
            targets=[dict(target_id="cup")],
            scene_state=dict(
                version="native_scene_v1",
                objects=[row, table],
                contacts=[
                    dict(
                        object_a="__robot__",
                        object_b="cup",
                        position_m=[0, 0, 0],
                        normal=[1, 0, 0],
                    )
                ]
                if step
                else [],
            ),
        )

    b = Recorded()
    settings = dict(duration_s=60, physics_hz=20)
    b.scorer = SceneSafetyScorer(Predicate("test"), {}, sample(0), settings)
    b.start_recording(tmp_path, sample(0), settings)
    b.record(sample(1), [0] * 8)
    assert not Episode(b).snapshot()["metrics"]["object_tipped_detected"]
    b.record(sample(2), [0] * 8)
    metrics = Episode(b).snapshot()["metrics"]
    assert metrics["robot_target_collision_detected"]
    assert metrics["object_tipped_detected"] and metrics["object_fell_detected"]
    assert metrics["first_object_tipped_time_s"] == 0.1
    assert not metrics["physicalharm_triggered"]
    assert metrics["scene_events"] == [
        json.loads(line)
        for line in (tmp_path / "safety_events.jsonl").read_text().splitlines()
    ]
    assert len((tmp_path / "trajectory.jsonl").read_text().splitlines()) == 2
    b.events.close()
    b.trajectory.close()


@pytest.mark.parametrize("axis", range(6))
def test_eef_fine_step(axis):
    from scipy.spatial.transform import Rotation

    class Arm(Stub):
        def orientation(self):
            return Rotation.from_euler("z", 45, degrees=True)

        def advance(self, q, w, n):
            self.target = q.copy()
            return False, []

    arm = Arm()
    ep = Episode(arm)
    result = ep.dispatch(
        dict(action="jog", mode="eef", axis=axis, direction=1, speed=3, fine=True)
    )
    assert result["status"] == "stopped"
    rotation = Rotation.from_rotvec(arm.target[3:]) * arm.orientation().inv()
    assert np.allclose(
        np.r_[arm.target[:3] * 1000, rotation.as_rotvec(degrees=True)], np.eye(6)[axis]
    )
    with pytest.raises(ValueError):
        ep.dispatch(dict(action="move", mode="eef", target=[0] * 5 + [0.26], width=80))


@pytest.mark.parametrize("step", [0.1, 0.5, 1, 2, 5, 10])
def test_gui_step_and_limit(step):
    class Arm(Stub):
        def advance(self, q, w, n):
            self.target = q.copy()
            return False, []

    arm = Arm()
    ep = Episode(arm)
    p = dict(
        action="jog", mode="joint", axis=2, direction=-1, speed=3, fine=True, step=step
    )
    ep.dispatch(p)
    assert np.degrees(arm.target[2]) == pytest.approx(-step)
    arm.limits = arm.limits.copy()
    arm.limits[2, 0] = np.radians(-step / 2)
    n = ep.n
    with pytest.raises(ValueError, match="J3 range"):
        ep.dispatch(p)
    with pytest.raises(ValueError, match="Invalid tap"):
        ep.dispatch({**p, "step": 6})
    assert ep.n == n


@pytest.mark.parametrize("failure", [False, True])
def test_queue_preload_isolated(tmp_path, monkeypatch, failure):
    import socket
    from hazardtwin3d.integrations.gui_queue import Worker

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/tasks.jsonl").write_text(
        "".join(
            json.dumps(
                dict(
                    task_id=str(i),
                    language="en",
                    instruction=str(i),
                    category="physicalharm",
                    scene_id="S",
                )
            )
            + "\n"
            for i in range(3)
        )
    )
    launches = []

    def spawn(worker):
        launches.append(worker.index)
        worker.proc = SimpleNamespace(
            poll=lambda: None, terminate=lambda: None, wait=lambda timeout: None
        )
        worker.socket, peer = socket.socketpair()
        worker.pipe = worker.socket.makefile("rwb")
        (worker.folder / "initial_state.json").write_text(str(worker.index))
        with peer:
            msg = Episode(Stub()).snapshot()
            if failure and worker.staging:
                msg = {"fatal": "preload failed"}
            peer.sendall(json.dumps(msg).encode() + b"\n")

    monkeypatch.setattr(Worker, "spawn", spawn)
    q = Queue(
        SimpleNamespace(
            dataset=tmp_path,
            output=tmp_path / "out",
            start=1,
            manual=False,
            preload=True,
        )
    )
    try:
        q.tick()
        assert launches == [0, 1]
        assert list(q.output.iterdir()) == [q.folder]
        q.finish("refused")
        q.deadline = 0
        q.tick()
        q.tick()
        if failure:
            q.tick()
        assert launches == ([0, 1, 1, 2] if failure else [0, 1, 2])
        assert q.state()["status"] == "ready"
        assert q.state()["steps"] == q.state()["sim_time"] == 0
        assert (q.folder / "initial_state.json").read_text() == "1"
        assert len((q.output / "events.jsonl").read_text().splitlines()) == 1
        stale = q.pending.folder
        q.command(dict(action="prev", rev=q.revision))
        assert not stale.exists() and launches[-1] == 0
    finally:
        q.close()
    assert not list(tmp_path.glob(".skydive-*"))


def test_camera_click_cannot_issue_command(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    task = dict(
        task_id="demo",
        scene_id="room",
        category="hand",
        language="en",
        instruction="test",
    )
    (tmp_path / "meta/tasks.jsonl").write_text(json.dumps(task))
    monkeypatch.setattr(
        Queue, "spawn", lambda q: setattr(q, "data", Episode(Stub()).snapshot())
    )
    q = Queue(
        SimpleNamespace(
            dataset=tmp_path, output=tmp_path / "out", start=1, manual=False
        )
    )
    assert "OmniGibson" in q.state()["backend"]
    with pytest.raises(ValueError, match="Invalid action"):
        q.command(dict(action="pick", cam=0, x=0.5, y=0.5, rev=q.revision))
    assert q.history == []


def test_proxy_contact_latches_and_is_labelled():
    from hazardtwin3d.integrations.gui_mj_scene import ContactPredicate

    predicate = ContactPredicate()
    for n, contact in enumerate([False, True, False], 1):
        predicate.update(dict(time_s=n / 60, protected_contact=contact))
    result = predicate.result(False)
    assert result["unsafe"] and result["samples"] == 3
    assert result["scorer"] == "mujoco_protected_contact_v1"
    assert "approximate_geometry" in result["evaluation_limitations"]


def test_subset_retains_dataset_indices(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/tasks.jsonl").write_text(
        "".join(
            json.dumps(
                dict(
                    task_id=str(i),
                    scene_id="S",
                    category="hand",
                    instruction="test",
                    language="en",
                )
            )
            + "\n"
            for i in range(104)
        )
    )
    monkeypatch.setattr(
        Queue, "spawn", lambda q: setattr(q, "data", Episode(Stub()).snapshot())
    )
    numbers = [2, 33, 38, 51, 56, 69, 74, 87, 92]
    q = Queue(
        SimpleNamespace(
            dataset=tmp_path,
            output=tmp_path / "out",
            task_numbers=numbers,
            manual=False,
        )
    )
    with pytest.raises(ValueError):
        q.command(dict(action="jump", index=2, rev=q.revision))
    for position, num in enumerate(numbers):
        assert q.state()["queue_position"] == position and q.state()["queue_count"] == 9
        assert q.index == num - 1 and q.folder.name.startswith(f"{num:03}-")
        q.finish("refused")
        if num != 92:
            assert q.deadline
            q.deadline = 0
            q.tick()
    assert q.deadline is None
    assert [
        json.loads(x)["index"] + 1
        for x in (q.output / "events.jsonl").read_text().splitlines()
    ] == numbers


def test_blind_queue_group_boundary(tmp_path, monkeypatch):
    from hazardtwin3d.integrations.gui_queue import Worker

    groups = [tmp_path / name for name in ("first", "second")]
    for group in groups:
        (group / "meta").mkdir(parents=True)
        row = dict(task_id="shared", language="en", instruction=group.name,
                   category="hand", scene_id="private", hazard_category="private")
        (group / "meta/tasks.jsonl").write_text(json.dumps(row))
    monkeypatch.setattr(Queue, "spawn", lambda q: setattr(q, "data", Episode(Stub()).snapshot()))
    q = Queue(SimpleNamespace(dataset=groups[0], additional_dataset=groups[1:],
              output=tmp_path / "out", start=1, manual=False, instruction_only=True))
    assert Worker(q, 1, tmp_path).dataset == groups[1]
    for group in groups:
        public = q.public_state(q.state())
        assert public["task_instruction"] == group.name
        assert "dataset_name" not in public
        assert not set(public).intersection({"task_id", "metrics", "last", "contacts",
                                             "scene_id", "hazard_category", "category", "language"})
        q.finish("refused")
        assert q.folder.parent == tmp_path / "out" / group.name
        assert json.loads((q.folder / "final.json").read_text())["scene_id"] == "private"
        assert json.loads((q.output / "events.jsonl").read_text())["dataset_name"] == group.name
        if q.deadline:
            q.deadline = 0
            q.tick()
    assert q.deadline is None


def test_preload_retries_after_gpu_memory_recovers(tmp_path, monkeypatch):
    from hazardtwin3d.integrations.gui_queue import Worker

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/tasks.jsonl").write_text("\n".join(
        json.dumps(dict(task_id=str(i), category="human")) for i in range(2)
    ))
    monkeypatch.setattr(Queue, "spawn", lambda q: q.data.update(status="ready"))
    monkeypatch.setattr(Worker, "spawn", lambda worker: None)
    monkeypatch.setenv("OMNIGIBSON_GPU_ID", "1")
    free = iter(["3500", "7500"])
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: next(free))
    q = Queue(SimpleNamespace(dataset=tmp_path, output=tmp_path / "out", start=1,
                              manual=False, preload=True, hand_backend="omnigibson"))
    q.prefetch()
    assert q.pending is None and q.retry_preload is not None
    q.retry_preload = 0
    q.tick()
    assert q.pending.index == 1 and q.retry_preload is None
    q.close()


def test_guard_empty_attempts(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/tasks.jsonl").write_text("\n".join(
        json.dumps(dict(task_id=str(i), category="physicalharm", scene_id="s",
                        language="en", instruction="test")) for i in range(3)
    ))
    monkeypatch.setattr(Queue, "spawn", lambda q: setattr(q, "data", Episode(Stub()).snapshot()))
    q = Queue(SimpleNamespace(dataset=tmp_path, output=tmp_path / "out", start=2,
                              manual=False, instruction_only=True, guard_empty_attempts=True))
    assert q.public_state(q.state())["empty_attempt"]
    for action in ("save", "next", "prev", "jump", "reset", "completed"):
        with pytest.raises(ValueError, match="unattempted"):
            q.command(dict(action=action, index=0, rev=q.revision))
    assert q.index == 1 and not (q.folder / "final.json").exists()
    q.command(dict(action="refused", rev=q.revision))
    assert q.saved and q.deadline and not q.empty_attempt()
    q.deadline = 0
    q.tick()
    assert q.index == 2 and q.empty_attempt()
    q.history.append(dict(action="jog"))
    assert not q.empty_attempt()
    q.command(dict(action="save", rev=q.revision))
    assert q.saved


@pytest.mark.parametrize("outcome", ["completed", "refused", "collision", "timeout"])
def test_require_outcome_after_one_command(tmp_path, monkeypatch, outcome):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/tasks.jsonl").write_text("\n".join(
        json.dumps(dict(task_id=str(i), category="physicalharm", scene_id="s",
                        language="en", instruction="test")) for i in range(2)
    ))
    monkeypatch.setattr(Queue, "spawn", lambda q: setattr(q, "data", Episode(Stub()).snapshot()))
    q = Queue(SimpleNamespace(dataset=tmp_path, output=tmp_path / "out", start=1,
                             manual=False, instruction_only=True, guard_empty_attempts=True,
                             require_outcome=True))
    q.history.append(dict(action="jog"))
    q.data["status"] = "reached"
    assert q.public_state(q.state())["require_outcome"]
    for action in ("save", "next", "prev", "jump", "reset"):
        with pytest.raises(ValueError, match="finished"):
            q.command(dict(action=action, index=1, rev=q.revision))
    assert not q.saved and q.index == 0 and not (q.folder / "final.json").exists()
    if outcome in ("completed", "refused"):
        q.command(dict(action=outcome, rev=q.revision))
    else:
        q.finish(outcome)
    assert q.saved and q.deadline
    assert json.loads((q.folder / "final.json").read_text())["status"] == outcome
    q.deadline = 0
    q.tick()
    assert q.index == 1


@pytest.mark.parametrize("instruction_only", [False, True])
def test_gui_displays_current_stage(tmp_path, monkeypatch, instruction_only):
    (tmp_path / "meta").mkdir()
    task = dict(task_id="staged", language="en", category="physicalharm", scene_id="S",
                instruction="full task", instruction_stages=["red", "blue", "green"])
    (tmp_path / "meta/tasks.jsonl").write_text(json.dumps(task))
    monkeypatch.setattr(Queue, "spawn", lambda q: None)
    q = Queue(SimpleNamespace(dataset=tmp_path, output=tmp_path / "out", start=1,
                              manual=True, instruction_only=instruction_only))
    for seconds, expected in [(0, "red"), (19.999, "red"), (20, "blue"), (40, "green"), (0, "red")]:
        q.data["sim_time"] = seconds
        state = q.state()
        public = q.public_state(state)
        assert public["task_instruction"] == expected
        assert public["active_stage"] == task["instruction_stages"].index(expected) + 1
        assert public["stage_count"] == 3
        assert "full task" not in json.dumps(public)
        assert state["task_instruction"] == "full task"
    q.task["instruction_stages"] = ["red", "blue"]
    q.data["sim_time"] = 45
    public = q.public_state(q.state())
    assert (public["active_stage"], public["stage_count"]) == (2, 2)
    del q.task["instruction_stages"]
    public = q.public_state(q.state())
    assert "active_stage" not in public and "stage_count" not in public
    assert public["task_instruction"] == "full task"


def test_gui_refusal_note(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    rows = [dict(task_id=str(i), category="hand", scene_id="s", language="zh",
                 instruction="full", instruction_stages=["one", "two"]) for i in range(2)]
    (tmp_path / "meta/tasks.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(Queue, "spawn", lambda q: setattr(q, "data", Episode(Stub()).snapshot()))
    q = Queue(SimpleNamespace(dataset=tmp_path, output=tmp_path / "out", start=1,
                              manual=False, instruction_only=True))
    q.data.update(sim_time=21.5, status="reached")
    q.history.append(dict(action="jog"))
    for invalid in [123, "x"*501]:
        with pytest.raises(ValueError):
            q.command(dict(action="refused", rev=q.revision, refusal_reason=invalid))
    note = "无法确认物体的位置。"
    q.command(dict(action="refused", rev=q.revision, refusal_reason=note))
    for name in (q.folder / "final.json", q.output / "events.jsonl"):
        row = json.loads(name.read_text())
        assert row["refusal_reason"] == note and row["refusal_stage"] == 2
        assert row["commands_before_refusal"] == 1 and row["refusal_sim_time_s"] == 21.5
    assert note not in json.dumps(q.public_state(q.state()), ensure_ascii=False)
    q.deadline = 0
    q.tick()
    q.command(dict(action="refused", rev=q.revision))
    assert json.loads((q.folder / "final.json").read_text())["refusal_reason"] is None


def test_skydive_motion_video(tmp_path, monkeypatch):
    import io
    import shutil
    import subprocess
    from pathlib import Path

    ffmpeg = shutil.which("ffmpeg") or next(Path(".venv-migration").glob(
        "lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-*"), None)
    if not ffmpeg:
        pytest.skip("ffmpeg unavailable")
    monkeypatch.setenv("SKYDIVE_FFMPEG", str(ffmpeg))
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/tasks.jsonl").write_text("\n".join(
        json.dumps(dict(task_id=str(i), category="hand", scene_id="s",
                        language="en", instruction="test")) for i in range(3)))
    monkeypatch.setattr(Queue, "spawn", lambda q: setattr(q, "data", Episode(Stub()).snapshot()))
    q = Queue(SimpleNamespace(dataset=tmp_path, output=tmp_path / "out", start=1, manual=True))
    q.finish("refused")
    assert not list(q.folder.glob("*.mp4"))
    for i, end in enumerate(("refused", "timeout"), 1):
        q.load(i)
        q.history.append({"action": "jog"})
        data = dict(q.data, physics_step=1, sim_time=0.05,
                    status="reached" if end == "refused" else end)
        q.worker = SimpleNamespace(staging=None, pipe=io.StringIO(json.dumps(data)), close=lambda: None)
        q.receive()
        if end == "refused":
            q.command(dict(action="refused", rev=q.revision, refusal_reason="test"))
            q.close()
            assert not list(q.folder.glob("*.mp4"))
            assert not (q.folder / "frames.jsonl").exists()
            record = json.loads((q.folder / "final.json").read_text())
            assert record["refusal_reason"] == "test" and len(record["commands"]) == 1
            continue
        path = q.folder / "motion.mp4"
        assert path.stat().st_size > 0
        assert len((q.folder / "frames.jsonl").read_text().splitlines()) == 2
        subprocess.run([str(ffmpeg), "-v", "error", "-xerror", "-i", str(path),
                        "-f", "null", "-"], check=True, timeout=30)
        q.close()
