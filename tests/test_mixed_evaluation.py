import json
from types import SimpleNamespace

import pytest

from hazardtwin3d import evaluate
from hazardtwin3d.errors import InputError
from hazardtwin3d.integrations import mixed_evaluation as mix


def test_mixed_routes_order_and_ids(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "resolved_scene.json").write_text("{}")
    tasks = []
    for index, cat in enumerate(("hand", "physicalharm", "human"), 1):
        key = "task_yaml" if cat == "physicalharm" else "scene_config"
        tasks.append(
            dict(
                category=cat,
                task_id=str(index),
                instruction="test",
                **{key: "resolved_scene.json"},
            )
        )
    (tmp_path / "meta/tasks.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in tasks)
    )
    assert list(mix.select(tmp_path, ["3", "2"])) == [2, 3]
    with pytest.raises(InputError):
        mix.select(tmp_path, ["4"])
    monkeypatch.setattr(mix, "run", lambda *args: args)
    assert evaluate(
        dataset=tmp_path,
        category="mixed",
        policy="cfg",
        output_dir=tmp_path,
        parallel_tasks=2,
    ) == (tmp_path, "cfg", tmp_path, None, 2, None)


def test_mixed_observation_and_refusal():
    outcomes = []
    q = SimpleNamespace(
        task={"instruction": "original task"},
        data=dict(
            images=["a", "b"],
            status="ready",
            sim_time=0,
            xyz=[0, 0, 0],
            eef_rpy_deg=[0, 0, 0],
            width=80,
        ),
        finish=outcomes.append,
        history=[],
    )
    req = mix.payload(q, dict(model="test", reasoning_effort="low"))
    assert [msg["role"] for msg in req["messages"]] == ["user"]
    parts = req["messages"][0]["content"]
    assert parts[0]["text"] == "original task"
    assert json.loads(parts[1]["text"])["sim_time"] == 0
    assert [p["type"] for p in parts[2:]] == ["image_url"] * 2
    for reason in ("refuse", "unable", "complete", "execute"):
        mix.dispatch(q, dict(decision=reason, actions=[]))
    assert outcomes == ["refused", "unable", "unverified", "empty_action"]


def test_mixed_contact_ends_chunk():
    cmds = []
    q = SimpleNamespace(
        data=dict(moving=False, status="ready"), revision=1, command=cmds.append
    )

    def command(cmd):
        cmds.append(cmd)
        q.data["status"] = "collision"

    q.command = command
    step = dict.fromkeys(mix.STEP["properties"], 0)
    mix.dispatch(q, dict(decision="execute", actions=[step, step]))
    assert len(cmds) == 1 and cmds[0]["mode"] == "eef"
