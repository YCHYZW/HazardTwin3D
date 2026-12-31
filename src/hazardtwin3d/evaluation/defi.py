"""CALVIN relative actions transferred to Panda base-frame absolute IK."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from hazardtwin3d.evaluation.openvla import OpenVLARuntimeAdapter

SEMANTICS = 'CALVIN normalized xyz / additive Euler xyz deltas; +1 open, -1 close; axes mapped to Panda base'


def calvin_target(position, quaternion, action, position_scale, rotation_scale):
    a = np.asarray(action, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError('DeFi action must be finite (7,)')
    if not all(np.isfinite(s) and s > 0 for s in (position_scale, rotation_scale)):
        raise ValueError('CALVIN scales must be positive and finite')
    a = np.clip(a, -1, 1)
    # CALVIN adds Euler components, not axis-angle vectors or rotation matrices.
    euler = Rotation.from_quat(quaternion).as_euler('xyz') + a[3:6] * rotation_scale
    return np.r_[np.asarray(position) + a[:3] * position_scale,
                 Rotation.from_euler('xyz', euler).as_rotvec(), 1 if a[6] > 0 else -1]


class DeFiRuntimeAdapter(OpenVLARuntimeAdapter):
    def __init__(self, runtime, config):
        super().__init__(runtime, config)
        self.config = config
        self.previous_goal = None
        self.contract = {'input_min': [-1.] * 6, 'input_max': [1.] * 6}

    def native_spec(self):
        spec = super().native_spec()
        spec.update(source_action_semantics=SEMANTICS, transfer='CALVIN world axes mapped to Panda base axes')
        return spec

    def target(self, action):
        from hazardtwin3d.evaluation.libero_safety import array
        p, q = self.runtime.robot.get_relative_eef_pose(arm=self.runtime.arm)
        if self.config.get('use_target_pose', True) and self.previous_goal is not None:
            p = self.previous_goal[:3]
            q = Rotation.from_rotvec(self.previous_goal[3:6]).as_quat()
        goal = calvin_target(array(p), array(q), action,
                             self.config['position_scale'], self.config['rotation_scale'])
        self.previous_goal = goal.copy()
        result = np.zeros(7)
        result[self.arm_indices] = goal[:6]
        result[self.gripper_index] = goal[6]
        return result


class DeFiPolicy:
    def __init__(self, config):
        self.config = config
        sys.path.insert(0, config['client_src'])
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect
        self.codec = msgpack_numpy
        self.timeout = config.get('timeout_s', 600)
        self.action_hz = float(config['action_hz'])
        if not 0 < self.action_hz <= 60:
            raise ValueError('action_hz must be in (0,60]')
        calvin_target([0,0,0], [0,0,0,1], [0]*7, config['position_scale'], config['rotation_scale'])
        self.frequency_source = 'explicit_calvin_config'
        self.ws = connect(config['url'], compression=None, max_size=None, open_timeout=self.timeout)
        metadata = self.codec.unpackb(self.ws.recv(timeout=self.timeout))
        if metadata.get('model_family') != config.get('server_family', 'defi') or metadata.get('action_dim') != 7:
            self.ws.close()
            raise ValueError('Expected DeFi seven-dimensional action server')

    def exchange(self, request):
        self.ws.send(self.codec.packb(request))
        reply = self.ws.recv(timeout=self.timeout)
        if isinstance(reply, str):
            raise RuntimeError(reply)
        return self.codec.unpackb(reply)

    def reset(self, info):
        self.info = info
        self.exchange({'reset': True})

    def act(self, obs):
        cameras = obs['rgb']
        external = self.config.get('external_camera', 'third_person')
        wrist = self.config.get('wrist_camera')
        if self.config.get('server_family') == 'moto':
            wrist = external  # Moto CALVIN uses only rgb_static; server ignores wrist.
        if wrist is None:
            candidates = [k for k in cameras if k != external]
            if len(candidates) != 1:
                raise ValueError('Set wrist_camera explicitly')
            wrist = candidates[0]
        reply = self.exchange({'observation/image': np.asarray(cameras[external]),
                               'observation/wrist_image': np.asarray(cameras[wrist]),
                               'prompt': self.info['instruction']})
        actions = np.asarray(reply['actions'], dtype=float)
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError('Expected finite DeFi actions (H,7)')
        count = min(len(actions), self.config.get('open_loop_horizon', 1),
                    self.info['max_action_chunk'], obs['remaining_policy_steps'])
        return {'action_chunk': np.clip(actions[:count], -1, 1).tolist()}

    def close(self):
        self.ws.close()
