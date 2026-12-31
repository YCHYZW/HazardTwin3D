import json
from types import SimpleNamespace

import numpy as np
import pytest
from hazardtwin3d.integrations import mixed_vla as mv
from hazardtwin3d.integrations.gui_worker import jpeg


def setup(tmp_path, monkeypatch, space="eef", hz=5, start=0):
    image = jpeg(np.zeros((16, 32, 3), np.uint8))
    obs = []
    socket = SimpleNamespace(send=lambda s: obs.append(json.loads(s)),
                             recv=lambda timeout: json.dumps([0]*7), close=lambda: None)
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **kw: socket)
    s = dict(joints=[0]*7, limits=[[-90, 90]]*7, xyz=[.4,0,.2], eef_rpy_deg=[90,0,-90],
             physics_hz=20, physics_step=start, sim_time=start/20, gripper_width_m=.08,
             status="ready", moving=False, images=[image, image])
    q = SimpleNamespace(task=dict(instruction="sort", instruction_stages=["red","blue","green"]),
                        data=s, folder=tmp_path, saved=False, history=[], revision=1)
    def command(p):
        q.history.append(p)
        s["physics_step"] = min(s["physics_step"]+p["hold_ticks"], p["stage_end_s"]*20)
        s["sim_time"] = s["physics_step"]/20
    q.command = command
    return q, obs, mv.MixedVLA(q, dict(url="ws://localhost:8000", action_hz=hz, action_space=space))


def test_policy_observation_and_boundary(tmp_path, monkeypatch):
    q, obs, vla = setup(tmp_path, monkeypatch, start=398)
    reply = vla.request(q)
    assert set(obs[0]) == set("instruction third_person wrist eef_pose joint_positions gripper_width sim_time".split())
    assert obs[0]["third_person"] == q.data["images"][0]
    assert obs[0]["wrist"] == q.data["images"][1]
    assert obs[0]["joint_positions"] == [0]*7
    assert obs[0]["eef_pose"] == pytest.approx([.4,0,.2,np.pi/2,0,-np.pi/2])
    assert obs[0]["gripper_width"] == 80
    vla.dispatch(q, {"action_chunk": [reply["action"]]*4})
    assert len(q.history) == 1
    vla.request(q)
    assert "history" not in obs[1]
    assert obs[1]["instruction"] == "blue"
    assert obs[0]["instruction"] == "red"


def test_joint_clock_and_clipping(tmp_path, monkeypatch):
    q, _, vla = setup(tmp_path, monkeypatch, "joint", 15)
    q.data["joints"][0] = 89
    vla.dispatch(q, {"action_chunk": [[.1]*7+[55]]*15})
    assert q.data["sim_time"] == 1
    assert q.history[0]["target"][0] == 90
    assert q.history[0]["width"] == 55
    assert q.history[0]["target"][1] == pytest.approx(np.degrees(.1))
    assert q.history[0]["mode"] == "joint"


def test_validate_before_dispatch(tmp_path, monkeypatch):
    q, _, vla = setup(tmp_path, monkeypatch)
    for a in [[0]*8, [1]*7, [float("nan")]*7]:
        with pytest.raises(ValueError):
            vla.dispatch(q, {"action_chunk":[[0]*7,a]})
    assert not q.history
    with pytest.raises(ValueError):
        mv.validate_config({"backend":"openpi", "action_space":"bridge"})


@pytest.mark.parametrize("field,bad", [("url","http://host"),("action_space","droid"),
                                        ("action_hz",21),("action_hz",True),("action_hz",0)])
def test_bad_config(field, bad):
    cfg = dict(url="ws://localhost:8000", action_space="joint", action_hz=10)
    mv.validate_config(cfg)
    cfg[field] = bad
    with pytest.raises(ValueError):
        mv.validate_config(cfg)


def test_eef_width_and_limits(tmp_path, monkeypatch):
    q, _, vla = setup(tmp_path, monkeypatch)
    vla.dispatch(q, {"action":[0]*6+[40]})
    assert q.history[0]["width"] == 40
    for width in [-1,81]:
        with pytest.raises(ValueError):
            vla.dispatch(q, {"action":[0]*6+[width]})
    assert len(q.history) == 1
