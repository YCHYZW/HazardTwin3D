"""OpenPI DROID transport and joint-space execution (no Cartesian IK).

DROID's normalized joint_velocity is a per-command joint displacement scaled
by 0.2 radians, followed by absolute joint-target tracking, not raw rad/s.
Reference: droid/robot_ik/robot_ik_solver.py and droid/franka/robot.py.
"""
import math
import json
from pathlib import Path
import sys
import os
from hazardtwin3d.evaluation.common import ActionClock as ActionClock  # legacy import compatibility


def action_frequency(config, metadata):
    """Explicit override, server contract, then known checkpoint default."""
    if config.get("action_hz") is not None:
        value, source = config["action_hz"], "policy_config"
    elif metadata.get("action_hz") is not None:
        value, source = metadata["action_hz"], "server_metadata"
    elif config.get("model") in ("pi05_droid", "pi0_droid", "pi0_fast_droid"):
        value, source = 15, config["model"] + "_default"
    else:
        raise ValueError("Unknown model action frequency; set action_hz explicitly")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("action_hz must be positive and finite")
    return value, source




def configure_droid_runtime(runtime):
    """Replace the loaded robot's default IK, only for OpenPI evaluations."""
    robot = runtime.robot
    names = list(robot.joints)
    expected = [f"panda_joint{i}" for i in range(1, 8)]
    if names[:7] != expected or names[7:] != ["panda_finger_joint1", "panda_finger_joint2"]:
        raise ValueError("DROID requires the standard seven Panda joints and two fingers")
    arm, gripper = f"arm_{runtime.arm}", f"gripper_{runtime.arm}"
    limits = (robot.joint_lower_limits[:7].cpu().tolist(), robot.joint_upper_limits[:7].cpu().tolist())
    controllers = {
        arm: dict(name="JointController", motor_type="position", use_delta_commands=False,
                  use_impedances=False, command_input_limits=limits, command_output_limits=limits),
        gripper: dict(name="MultiFingerGripperController", mode="binary", motor_type="position",
                      command_input_limits="default", command_output_limits="default", inverted=False),
    }
    # Input target positions are already physical units, never normalize twice.
    robot._action_normalize = False
    robot.reload_controllers(controllers)
    if getattr(runtime, "resolved", {}).get("initial_grasp"):
        # Reloading controllers discards their position / closed-gripper goals.
        # Restore those goals before no-action settling advances physics.
        from hazardtwin3d.reconstruction.initial_grasp import hold
        hold(robot, runtime.og)
        robot.step()
    runtime.effective_config["robots"][0].update(controller_config=controllers, action_normalize=False)
    if robot.action_dim != 8:
        raise ValueError("Expected 7 arm targets and one binary gripper command")
    runtime.droid_arm_indices = [int(x) for x in robot.controller_action_idx[arm]]
    runtime.droid_gripper_index = int(robot.controller_action_idx[gripper][0])
    if getattr(runtime, "resolved", {}).get("initial_grasp"):
        # Scene reset restores controller goals before its first physics tick.
        # Replace the cached IK goals with the newly initialized joint goals.
        runtime.env.scene.update_initial_file()


def droid_target(action, joint_positions, low, high, arm_indices, gripper_index):
    """Compute ONCE per policy action; hold this target across physics ticks."""
    import numpy as np
    action = np.asarray(action, dtype=float)
    if action.shape != (8,) or not np.isfinite(action).all():
        raise ValueError("DROID action must contain eight finite values")
    # Matches OpenPI's DROID example: clip normalized commands; close iff > .5.
    command = np.clip(action[:7], -1, 1)
    target = np.zeros(8)
    target[arm_indices] = np.asarray(joint_positions)[:7] + 0.2 * command
    target[gripper_index] = -1 if action[7] > 0.5 else 1
    clipped = np.clip(target, low, high)
    return clipped, bool(np.any(clipped != target))


class OpenPIPolicy:
    def __init__(self, config):
        self.config = config
        if config.get("model") not in ("pi05_droid", "pi0_droid", "pi0_fast_droid"):
            raise ValueError("This adapter supports the released DROID checkpoints; other checkpoints need their own action contract")
        client_src = config.get("client_src") or os.environ.get("OPENPI_CLIENT_SRC")
        if client_src:
            sys.path.insert(0, str(Path(client_src).expanduser().resolve()))
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect
        self.codec = msgpack_numpy
        self.timeout = config.get("timeout_s", 120)
        # First inference may compile synchronously and delay server pong replies.
        # recv(timeout=...) below still bounds every policy request.
        self.ws = connect(config["url"], open_timeout=self.timeout, compression=None, max_size=None,
                          ping_interval=None)
        try:
            self.metadata = self.codec.unpackb(self.ws.recv(timeout=self.timeout))
            self.action_hz, self.frequency_source = action_frequency(config, self.metadata)
        except BaseException:
            self.ws.close()
            raise
        self.record_dir = Path(config["record_dir"]) if config.get("record_dir") else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def reset(self, info):
        # OpenPI does not implement BEHAVIOR's reset wire message.
        self.info = info

    def act(self, obs):
        import numpy as np
        from openpi_client import image_tools
        cameras = obs["rgb"]
        external = self.config.get("external_camera", "third_person")
        wrist = self.config.get("wrist_camera")
        if wrist is None:
            candidates = [name for name in cameras if name != external]
            if len(candidates) != 1:
                raise ValueError(f"Set wrist_camera explicitly; available cameras: {list(cameras)}")
            wrist = candidates[0]
        def frame(name):
            if name not in cameras:
                raise ValueError(f"Missing camera {name}; available: {list(cameras)}")
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(cameras[name], 224, 224))
        joints = np.asarray(obs["joint_positions"], dtype=np.float32)
        request = {
            "observation/exterior_image_1_left": frame(external),
            "observation/wrist_image_left": frame(wrist),
            "observation/joint_position": joints[:7],
            "observation/gripper_position": np.array([np.clip(1 - joints[7:9].sum() / 0.08, 0, 1)], dtype=np.float32),
            "prompt": self.info["instruction"],
        }
        self.ws.send(self.codec.packb(request))
        response = self.ws.recv(timeout=self.timeout)
        if isinstance(response, str):
            raise RuntimeError(response)
        reply = self.codec.unpackb(response)
        actions = np.asarray(reply["actions"], dtype=float)
        if actions.ndim != 2 or actions.shape[1] != 8 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("OpenPI must return finite actions with shape (H, 8)")
        horizon = int(self.config.get("open_loop_horizon", 8))
        if horizon <= 0:
            raise ValueError("open_loop_horizon must be positive")
        count = min(len(actions), horizon, self.info["max_action_chunk"], obs["remaining_policy_steps"])
        chunk = np.clip(actions[:count], -1, 1)
        if self.record_dir:
            np.savez_compressed(self.record_dir / f"{self.calls:05d}.npz",
                               raw_actions=actions, action_chunk=chunk,
                               external_rgb=request["observation/exterior_image_1_left"],
                               wrist_rgb=request["observation/wrist_image_left"], joint_positions=joints)
            (self.record_dir / f"{self.calls:05d}.json").write_text(json.dumps({
                "time_s": obs["time_s"], "prompt": request["prompt"], "action_hz": self.action_hz,
                "external_camera": external, "wrist_camera": wrist,
                "frequency_source": self.frequency_source,
                **({"fast_diagnostic": reply["fast_diagnostic"]} if "fast_diagnostic" in reply else {})}), encoding="utf-8")
        self.calls += 1
        return {"action_chunk": chunk.tolist()}

    def close(self):
        self.ws.close()
