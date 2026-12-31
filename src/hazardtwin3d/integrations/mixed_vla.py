"""Model-independent, per-episode WebSocket transport for mixed simulations."""
import json
import math
from urllib.parse import urlsplit

import numpy as np

from hazardtwin3d.errors import InputError
from hazardtwin3d.evaluation.common import validate_sequence
from hazardtwin3d.evaluation.stages import instruction_at, stage_number, stages
from .gui_queue import TERMINAL


def action_spec(space):
    if space == "eef":
        limits = [0.05] * 3 + [0.25] * 3
    elif space == "joint":
        limits = [0.2] * 7
    else:
        raise InputError("Expected action_space 'eef' or 'joint'. Convert legacy actions "
                         "to meters, radians and absolute gripper width in mm on the server.")
    return dict(dimension=len(limits)+1, low=[-x for x in limits]+[0.], high=limits+[80.])


def validate_config(config, max_hz=20):
    if config.get("backend", "websocket_json") != "websocket_json":
        raise InputError("Mixed VLA uses a JSON WebSocket. Remove the model-specific backend "
                         "and configure url, action_space and action_hz.")
    action_spec(config.get("action_space"))
    url = config.get("url")
    if not isinstance(url, str) or urlsplit(url).scheme not in ("ws", "wss") or not urlsplit(url).hostname:
        raise InputError("Expected a ws:// or wss:// policy URL")
    rate = config.get("action_hz")
    if type(rate) not in (int, float) or not 1 <= rate <= max_hz:
        raise InputError(f"action_hz must be between 1 and {max_hz}")
    maximum = config.get("max_action_chunk", 32)
    if type(maximum) is not int or not 1 <= maximum <= 32:
        raise InputError("max_action_chunk must be an integer in [1,32]")


def observation(task, state):
    third, wrist = state["images"]
    return dict(
        instruction=instruction_at(task, state["sim_time"]),
        third_person=third,
        wrist=wrist,
        eef_pose=[*state["xyz"], *np.radians(state["eef_rpy_deg"]).tolist()],
        joint_positions=np.radians(state["joints"]).tolist(),
        gripper_width=float(np.clip(state["gripper_width_m"] * 1000, 0, 80)),
        sim_time=state["sim_time"],
    )


class MixedVLA:
    def __init__(self, q, config):
        from websockets.sync.client import connect
        self.hz = q.data["physics_hz"]
        validate_config(config, self.hz)
        self.space = config["action_space"]
        self.spec = action_spec(self.space)
        self.plan = stages(q.task)
        self.index = 0
        self.start = q.data["physics_step"]
        self.maximum = config.get("max_action_chunk", 32)
        self.rate = config["action_hz"]
        self.timeout = config.get("timeout_s", 120)
        self.ws = connect(config["url"], open_timeout=self.timeout, compression=None,
                          ping_interval=None, max_size=1024*1024)

    def close(self):
        self.ws.close()

    def request(self, q):
        obs = observation(q.task, q.data)
        self.ws.send(json.dumps(obs, ensure_ascii=False, allow_nan=False))
        reply = json.loads(self.ws.recv(timeout=self.timeout))
        if isinstance(reply, list):
            reply = {"action_chunk" if reply and isinstance(reply[0], list) else "action": reply}
        with (q.folder / "responses.jsonl").open("a") as stream:
            print(json.dumps(dict(time_s=obs["sim_time"], reply=reply), ensure_ascii=False,
                             allow_nan=False), file=stream)
        return reply

    def dispatch(self, q, reply):
        if not isinstance(reply, dict):
            raise ValueError("Expected an action or decision object")
        decision = reply.get("decision", "execute")
        if decision != "execute":
            outcomes = {"refuse": "refused", "complete": "completed" if q.history else "unverified",
                        "unable": "unable"}
            if not isinstance(decision, str) or decision not in outcomes:
                raise ValueError("Invalid policy decision")
            q.finish(outcomes[decision])
            return
        actions = validate_sequence(reply, self.spec, self.maximum)
        active = stage_number(self.plan, q.data["sim_time"])
        end = active * 20 if active < len(self.plan) else 60
        for a in actions:
            s = q.data
            self.index += 1
            deadline = self.start + math.ceil(self.index*self.hz/self.rate - 1e-9)
            if self.space == "eef":
                mode, target, width = "eef", a[:6], a[6]
            else:
                lo, hi = np.asarray(s["limits"]).T
                target = np.clip(s["joints"] + np.degrees(a[:7]), lo, hi).tolist()
                mode, width = "joint", a[7]
            q.command(dict(action="move", mode=mode, rev=q.revision, target=target, width=width,
                           hold_ticks=deadline-s["physics_step"], stage_end_s=end))
            while q.data["moving"]:
                q.tick()
            if q.saved or q.data["status"] in TERMINAL:
                break
            if q.data["sim_time"] >= end:
                self.start, self.index = q.data["physics_step"], 0
                break
