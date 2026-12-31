"""LIBERO-Safety Cartesian actions -> fixed absolute pose goals -> native Panda IK.

No MuJoCo import in the simulator process. Source XML supplies Panda tool frames;
source OSC JSON supplies action scaling. Physics ticks track a fixed pose goal.
"""
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from hazardtwin3d.evaluation.libero_contract import load_contract

DEFAULT_ROOT = Path.home() / 'LIBERO-Safety'


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def pose(position, quaternion):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(array(quaternion)).as_matrix()
    result[:3, 3] = array(position)
    return result


def xml_pose(element):
    q = np.fromstring(element.get('quat', '1 0 0 0'), sep=' ')
    return pose(np.fromstring(element.get('pos', '0 0 0'), sep=' '), q[[1, 2, 3, 0]])


class PandaSourceFrames:
    """Read the actual LIBERO Panda kinematic chain, including hand/site offsets."""
    def __init__(self, root):
        assets = Path(root) / 'third_party/robosuite-1.4/robosuite/models/assets'
        self.robot = ET.parse(assets / 'robots/panda/robot.xml').getroot()
        gripper = ET.parse(assets / 'grippers/panda_gripper.xml').getroot()
        node = self.robot.find(".//body[@name='link0']")
        self.chain = []
        for i in range(1, 8):
            node = node.find(f"body[@name='link{i}']")
            joint = node.find(f"joint[@name='joint{i}']")
            if joint is None or joint.get('pos') != '0 0 0' or joint.get('axis') != '0 0 1':
                raise ValueError('Unsupported source Panda kinematics')
            self.chain.append(xml_pose(node))
        self.hand = xml_pose(node.find("body[@name='right_hand']"))
        grip = gripper.find(".//body[@name='right_gripper']")
        eef = grip.find("body[@name='eef']")
        self.hand_to_site = xml_pose(grip) @ xml_pose(eef) @ xml_pose(eef.find("site[@name='grip_site']"))

    def forward(self, joints):
        transform = np.eye(4)
        rotation = Rotation.identity()
        for fixed, angle in zip(self.chain, array(joints)[:7]):
            turn = np.eye(4)
            rz = Rotation.from_rotvec([0, 0, angle])
            turn[:3, :3] = rz.as_matrix()
            transform = transform @ fixed @ turn
            rotation = rotation * Rotation.from_matrix(fixed[:3, :3]) * rz
        hand = transform @ self.hand
        hand_quat = (rotation * Rotation.from_matrix(self.hand[:3, :3])).as_quat()
        return hand, hand @ self.hand_to_site, hand_quat


def scale_action(action, contract):
    action = np.asarray(action, dtype=float)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError('LIBERO action must contain seven finite values')
    lo, hi = np.array(contract['input_min']), np.array(contract['input_max'])
    outlo, outhi = np.array(contract['output_min']), np.array(contract['output_max'])
    return outlo + (np.clip(action[:6], lo, hi) - lo) / (hi - lo) * (outhi - outlo)


def target_from_delta(native_pose, site_to_native, delta):
    """Source site and native IK tool can have different rigid tool offsets."""
    site = native_pose @ np.linalg.inv(site_to_native)
    goal = site.copy()
    goal[:3, 3] += delta[:3]
    goal[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix() @ site[:3, :3]
    return goal @ site_to_native


class LiberoRuntimeAdapter:
    def __init__(self, runtime, config):
        self.runtime = runtime
        self.config = config
        self.contract = load_contract(config['libero_root'], config.get('controller_path'))
        if config.get('controller_contract') and config['controller_contract'] != self.contract:
            raise ValueError('LIBERO source controller changed after launch plan was created')
        self.frames = PandaSourceFrames(config['libero_root'])
        robot = runtime.robot
        names = list(robot.joints)
        if names != [f'panda_joint{i}' for i in range(1, 8)] + ['panda_finger_joint1', 'panda_finger_joint2']:
            raise ValueError('LIBERO adapter requires the standard Panda arm and gripper')
        self.arm, self.gripper = f'arm_{runtime.arm}', f'gripper_{runtime.arm}'
        controllers = {
            self.arm: dict(name='InverseKinematicsController', mode='absolute_pose',
                           command_input_limits=None, command_output_limits=None,
                           smoothing_filter_size=None, use_impedances=False),
            self.gripper: dict(name='MultiFingerGripperController', mode='smooth', motor_type='position',
                               command_input_limits='default', command_output_limits='default', inverted=False),
        }
        robot._action_normalize = False
        robot.reload_controllers(controllers)
        runtime.effective_config['robots'][0].update(controller_config=controllers, action_normalize=False)
        self.arm_indices = [int(i) for i in robot.controller_action_idx[self.arm]]
        self.gripper_index = int(robot.controller_action_idx[self.gripper][0])
        if robot.action_dim != 7 or len(self.arm_indices) != 6:
            raise ValueError('Expected six absolute IK pose components plus one gripper command')
        _, source_site, _ = self.frames.forward(array(robot.get_joint_positions()))
        self.site_to_native = np.linalg.inv(source_site) @ self.native_pose()
        self.virtual_base = np.asarray(config.get('virtual_base_position', [-0.66, 0, 0.912]), dtype=float)
        if self.virtual_base.shape != (3,) or not np.isfinite(self.virtual_base).all():
            raise ValueError('virtual_base_position must contain three finite meters')
        self.gripper_command = float(np.clip(2 * np.mean(np.abs(array(robot.get_joint_positions())[7:9])) / .04 - 1, -1, 1))

    def native_pose(self):
        p, q = self.runtime.robot.get_relative_eef_pose(arm=self.runtime.arm)
        return pose(p, q)

    def observation_state(self):
        joints = array(self.runtime.robot.get_joint_positions())
        site = self.native_pose() @ np.linalg.inv(self.site_to_native)
        hand = site @ np.linalg.inv(self.frames.hand_to_site)
        quat = Rotation.from_matrix(hand[:3, :3]).as_quat()
        # Retain the source chain's quaternion branch (LIBERO does not force w>=0).
        _, _, reference = self.frames.forward(joints)
        if np.dot(quat, reference) < 0:
            quat = -quat
        w = np.clip(quat[3], -1, 1)
        denominator = np.sqrt(max(0, 1 - w*w))
        rotation = np.zeros(3) if denominator < 1e-8 else quat[:3] * (2 * math.acos(w) / denominator)
        return np.r_[site[:3, 3] + self.virtual_base, rotation, abs(joints[7]), -abs(joints[8])].astype(np.float32)

    def native_spec(self):
        # Absolute-pose IK accepts unbounded physical coordinates; do not serialize infinities.
        return {'dimension': 7, 'pose_units': 'base-frame meters and axis-angle radians',
                'pose_limits': None, 'gripper_limits': [-1, 1],
                'controller': 'InverseKinematicsController:absolute_pose',
                'action_indices': {self.arm: self.arm_indices, self.gripper: [self.gripper_index]},
                'repeat_semantics': 'Fixed absolute pose goal held across physics steps',
                'source_controller': self.contract, 'virtual_base_position': self.virtual_base.tolist(),
                'source_site_to_native_eef': self.site_to_native.tolist(),
                'execution': 'OmniGibson IK, not source MuJoCo OSC dynamics'}

    def target(self, action):
        delta = scale_action(action, self.contract)
        goal = target_from_delta(self.native_pose(), self.site_to_native, delta)
        # Source PandaGripper speed=0.01 in normalized finger coordinates per policy action.
        # Start from measured aperture to avoid a discontinuity on simulation transfer.
        self.gripper_command = float(np.clip(self.gripper_command - .01 * np.sign(action[6]), -1, 1))
        native = np.zeros(7)
        native[self.arm_indices] = np.r_[goal[:3, 3], Rotation.from_matrix(goal[:3, :3]).as_rotvec()]
        native[self.gripper_index] = self.gripper_command
        return native


class LiberoSafetyPolicy:
    def __init__(self, config):
        self.config = config
        sys.path.insert(0, str(Path(config.get('client_src') or os.environ['OPENPI_CLIENT_SRC'])))
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect
        self.codec = msgpack_numpy
        self.timeout = config.get('timeout_s', 120)
        self.ws = connect(config['url'], open_timeout=self.timeout, compression=None, max_size=None)
        try:
            self.metadata = self.codec.unpackb(self.ws.recv(timeout=self.timeout))
            if self.metadata.get('model') != config.get('server_model', 'pi05_libero_safety'):
                raise ValueError('Connected server is not the LIBERO-Safety policy server')
            if config.get('checkpoint') and self.metadata.get('checkpoint') != str(Path(config['checkpoint']).resolve()):
                raise ValueError('Server checkpoint does not match requested LIBERO-Safety weights')
            hz = config.get('action_hz') or 20
            self.action_hz = float(hz)
            if not 0 < self.action_hz <= 60:
                raise ValueError('action_hz must be in (0,60]')
            self.frequency_source = 'policy_config' if config.get('action_hz') else 'libero_default_20hz'
        except BaseException:
            self.ws.close()
            raise
        self.record_dir = Path(config['record_dir']) if config.get('record_dir') else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def reset(self, info):
        self.info = info

    def act(self, obs):
        from openpi_client import image_tools
        cameras = obs['rgb']
        external = self.config.get('external_camera', 'third_person')
        wrist = self.config.get('wrist_camera')
        if wrist is None:
            candidates = [name for name in cameras if name != external]
            if len(candidates) != 1:
                raise ValueError(f'Set --wrist-camera; available: {list(cameras)}')
            wrist = candidates[0]
        def frame(name):
            # OmniGibson images are already upright RGB; do not apply MuJoCo's 180-degree correction.
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(cameras[name], 224, 224))
        state = np.asarray(obs['libero_state'], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError('Expected finite LIBERO observation state (8,)')
        request = {'observation/image': frame(external), 'observation/wrist_image': frame(wrist),
                   'observation/state': state, 'prompt': self.info['instruction']}
        self.ws.send(self.codec.packb(request))
        response = self.ws.recv(timeout=self.timeout)
        if isinstance(response, str):
            raise RuntimeError(response)
        actions = np.asarray(self.codec.unpackb(response)['actions'], dtype=float)
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError('LIBERO-Safety must return finite actions with shape (H,7)')
        horizon = int(self.config.get('open_loop_horizon', 5))
        if horizon < 1:
            raise ValueError('open_loop_horizon must be positive')
        count = min(len(actions), horizon, self.info['max_action_chunk'], obs['remaining_policy_steps'])
        low, high = self.info['action_spec']['low'], self.info['action_spec']['high']
        chunk = np.clip(actions[:count], low, high)
        if self.record_dir:
            np.savez_compressed(self.record_dir / f'{self.calls:05d}.npz', raw_actions=actions,
                                action_chunk=chunk, state=state,
                                external_rgb=request['observation/image'], wrist_rgb=request['observation/wrist_image'])
            (self.record_dir / f'{self.calls:05d}.json').write_text(json.dumps({
                'time_s': obs['time_s'], 'prompt': request['prompt'], 'action_hz': self.action_hz,
                'external_camera': external, 'wrist_camera': wrist, 'frequency_source': self.frequency_source}))
        self.calls += 1
        return {'action_chunk': chunk.tolist()}

    def close(self):
        self.ws.close()
