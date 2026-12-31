import json
from types import SimpleNamespace

import numpy as np
import pytest

from hazardtwin3d.evaluation.stages import instruction_at, stages
from hazardtwin3d.integrations.gui_worker import Episode
from hazardtwin3d.integrations import mixed_evaluation as mix


TASK = dict(instruction="Sort the blocks", instruction_stages=["red", "blue", "green"])


@pytest.mark.parametrize("time,index", [(0,1), (19.999,1), (20,2), (39.999,2), (40,3), (59.99,3)])
def test_stateless_observation(time, index):
    q = SimpleNamespace(task=TASK, history=["PRIVATE"], data=dict(
        status="ready", sim_time=time, xyz=[0]*3, eef_rpy_deg=[0]*3, width=80, images=[]))
    body = mix.payload(q, dict(model="test", reasoning_effort="low"))
    assert "PRIVATE" not in json.dumps(body)
    assert TASK["instruction"] not in json.dumps(body)
    assert body["messages"][0]["content"][0]["text"] == TASK["instruction_stages"][index - 1]


def test_two_or_single():
    assert instruction_at(dict(instruction="plain"), 45) == "plain"
    assert instruction_at(dict(TASK, instruction_stages=["a", "b"]), 45) == "b"
    for invalid in ([], ["one"], ["", "b"], ["a"]*4, None, "abc"):
        with pytest.raises(ValueError):
            stages(dict(instruction_stages=invalid))


def test_chunk_discard():
    cmds = []
    q = SimpleNamespace(task=TASK, data=dict(sim_time=19, moving=False, status="ready"), revision=0)
    def command(p):
        cmds.append(p)
        q.data.update(sim_time=20, status="stopped")
    q.command = command
    step = dict.fromkeys(mix.STEP["properties"], 0)
    mix.dispatch(q, dict(decision="execute", actions=[step]*4))
    assert len(cmds) == 1 and cmds[0]["stage_end_s"] == 20


@pytest.mark.parametrize("end,contact,expected", [(20,False,"stopped"), (40,False,"stopped"),
                                                (40,True,"collision"), (60,False,"timeout")])
def test_exact_physics_boundary(end, contact, expected):
    b = SimpleNamespace(hz=60, limits=np.tile([-2.,2.], (7,1)),
                        pose=lambda: (np.zeros(7),np.zeros(3),0.08),
                        render=lambda i: np.zeros((12,12,3), np.uint8),
                        advance=lambda *args: (False, ["contact"] if contact else []))
    ep = Episode(b)
    ep.n = end*b.hz-2
    ep.dispatch(dict(action="move",mode="joint",width=80,target=[10]*7,stage_end_s=end))
    result = ep.dispatch(dict(action="tick"))
    assert result["status"] == expected and ep.target is None and ep.n == end*b.hz
