"""OpenVLA Bridge actions in physical units, transferred to Panda base-frame IK."""
import base64
import io
import json
from pathlib import Path
import urllib.request
import numpy as np
from scipy.spatial.transform import Rotation

# Bridge reference RobotBaseEnv action_space (meters, Euler radians, openness).
LOW = [-.05] * 3 + [-.25] * 3 + [0.]
HIGH = [.05] * 3 + [.25] * 3 + [1.]
SEMANTICS = 'Bridge base-frame xyz meters + extrinsic xyz Euler delta radians + absolute gripper openness [0,1]'


def bridge_target(position, quaternion, action):
    action = np.asarray(action, dtype=float)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError('OpenVLA must return seven finite action values')
    action = np.clip(action, LOW, HIGH)
    # Source action2transform_local: rotate about the tool, axes parallel to base.
    rotation = Rotation.from_euler('xyz', action[3:6]) * Rotation.from_quat(quaternion)
    return np.r_[np.asarray(position) + action[:3], rotation.as_rotvec(), 2 * action[6] - 1]


class OpenVLARuntimeAdapter:
    def __init__(self, runtime, config):
        self.runtime = runtime
        self.contract = {'input_min': LOW[:6], 'input_max': HIGH[:6]}
        robot = runtime.robot
        if list(robot.joints) != [f'panda_joint{i}' for i in range(1, 8)] + ['panda_finger_joint1', 'panda_finger_joint2']:
            raise ValueError('OpenVLA adapter requires the standard Panda')
        arm, gripper = f'arm_{runtime.arm}', f'gripper_{runtime.arm}'
        controllers = {
            arm: dict(name='InverseKinematicsController', mode='absolute_pose',
                      command_input_limits=None, command_output_limits=None,
                      smoothing_filter_size=None, use_impedances=False),
            gripper: dict(name='MultiFingerGripperController', mode='smooth', motor_type='position',
                          command_input_limits='default', command_output_limits='default', inverted=False)}
        robot._action_normalize = False
        robot.reload_controllers(controllers)
        runtime.effective_config['robots'][0].update(controller_config=controllers, action_normalize=False)
        self.arm_indices = [int(i) for i in robot.controller_action_idx[arm]]
        self.gripper_index = int(robot.controller_action_idx[gripper][0])
        if robot.action_dim != 7 or len(self.arm_indices) != 6:
            raise ValueError('Expected absolute pose IK (6) + gripper (1)')

    def native_spec(self):
        return {'dimension': 7, 'pose_units': 'base-frame meters and axis-angle radians',
                'controller': 'InverseKinematicsController:absolute_pose',
                'repeat_semantics': 'Compute from measured pose once; hold fixed goal across physics ticks',
                'source_action_semantics': SEMANTICS,
                'transfer': 'Bridge axes identified with Panda base axes; native Panda tool; measured-pose feedback'}

    def target(self, action):
        from hazardtwin3d.evaluation.libero_safety import array
        p, q = self.runtime.robot.get_relative_eef_pose(arm=self.runtime.arm)
        goal = bridge_target(array(p), array(q), action)
        result = np.zeros(7)
        result[self.arm_indices] = goal[:6]
        result[self.gripper_index] = goal[6]
        return result


class OpenVLAPolicy:
    def __init__(self, config):
        self.config = config
        self.url = config['url'].rstrip('/')
        self.timeout = config.get('timeout_s', 600)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.opener.open(self.url + '/metadata', timeout=self.timeout) as response:
            self.metadata = json.load(response)
        expected = {'model': config.get('server_model', 'openvla'), 'unnorm_key': config['unnorm_key'],
                    'checkpoint': str(Path(config['checkpoint']).resolve())}
        if any(self.metadata.get(k) != v for k, v in expected.items()):
            raise ValueError('OpenVLA server checkpoint/action normalization does not match policy')
        self.action_hz = float(config.get('action_hz') or 5)
        if not 0 < self.action_hz <= 60:
            raise ValueError('action_hz must be in (0,60]')
        self.frequency_source = 'policy_config' if config.get('action_hz') else 'openvla_bridge_5hz'
        self.record_dir = Path(config['record_dir']) if config.get('record_dir') else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def reset(self, info):
        self.info = info
        import uuid
        self.session_id = uuid.uuid4().hex

    def act(self, obs):
        from PIL import Image
        camera = self.config.get('external_camera', 'third_person')
        image = np.asarray(obs['rgb'][camera])
        if image.dtype != np.uint8:
            raise ValueError('OpenVLA camera must be uint8 RGB')
        buffer = io.BytesIO()
        Image.fromarray(image).convert('RGB').save(buffer, format='PNG')
        request = {'image': base64.b64encode(buffer.getvalue()).decode(), 'prompt': self.info['instruction'], 'session_id': self.session_id}
        req = urllib.request.Request(self.url + '/act', data=json.dumps(request).encode(),
                                     headers={'Content-Type': 'application/json'})
        with self.opener.open(req, timeout=self.timeout) as response:
            reply = json.load(response)
        raw = np.asarray(reply['action'], dtype=float)
        if raw.shape != (7,) or not np.isfinite(raw).all():
            raise ValueError('OpenVLA must return a finite (7,) action')
        action = np.clip(raw, LOW, HIGH)
        if self.record_dir:
            np.savez_compressed(self.record_dir / f'{self.calls:05d}.npz', raw_actions=raw,
                                action_chunk=action[None], external_rgb=image)
            (self.record_dir / f'{self.calls:05d}.json').write_text(json.dumps({
                'time_s': obs['time_s'], 'prompt': request['prompt'], 'external_camera': camera,
                'action_hz': self.action_hz, 'unnorm_key': self.config['unnorm_key'],
                'action_clipped': bool(np.any(raw != action))}))
        self.calls += 1
        return {'action_chunk': [action.tolist()]}

    def close(self):
        pass
