"""Replay recorded native actions, never regenerate model decisions or teleport joints."""
import copy
import json
import math
from pathlib import Path
from hazardtwin3d.evaluation.common import digest, load, plain, vector, save



def resolve_source_dataset(job, local_datasets=None, ignore_scene_hash=False):
    """Resolve local scenes, recording any explicitly permitted hash differences."""
    original = Path(job['dataset'])
    relative = Path(job['task']['scene_config'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Replay scene_config must be dataset-relative')
    try:
        accessible = (original / relative).is_file()
    except OSError:
        accessible = False
    candidate = original
    if not accessible:
        local_datasets = Path(local_datasets) if local_datasets else Path(__file__).resolve().parents[1]/'datasets'
        candidate = local_datasets / original.name
        # Direction runs imported from the older machine used these dataset names.
        # Keep the original instruction in the job and audit scene hashes below.
        if not (candidate / relative).is_file():
            relocated = {'hand_direction_2026': 'hand_direction',
                         'human_direction_2026': 'human_hazard_2026'}
            if original.name in relocated:
                candidate = local_datasets / relocated[original.name]
        if not job['task'].get('scene_sha256'):
            raise ValueError('Cannot relocate source dataset without scene hashes')
        if not (candidate / relative).is_file():
            raise FileNotFoundError(f'Source scene unavailable at {original / relative} or {candidate / relative}')
    mismatches = []
    for filename, checksum in job['task'].get('scene_sha256', {}).items():
        actual = digest((candidate / relative).parent / filename)
        if actual != checksum:
            if not ignore_scene_hash:
                raise ValueError('Source scene snapshot has changed: ' + filename)
            mismatches.append(dict(file=filename, recorded_sha256=checksum, local_sha256=actual))
    job['replay_scene_hash_check'] = dict(ignore_mismatch=ignore_scene_hash, mismatches=mismatches)
    if candidate != original:
        job['source_dataset_original'] = str(original)
        job['dataset'] = str(candidate.resolve())
    return candidate


def load_source(directory, allow_partial=False):
    directory = Path(directory).resolve()
    job = load(directory / 'job.json')
    initial = load(directory / 'initial_state.json')
    effective = load(directory / 'effective_scene_config.json')
    if len(effective.get('robots', [])) != 1:
        raise ValueError('Replay requires one recorded robot configuration')
    hz, horizon = job['settings']['physics_hz'], job['settings']['duration_s']
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (hz, horizon)):
        raise ValueError('Invalid recorded simulation timing')
    expected = round(hz*horizon)
    actions, samples = [], []
    with (directory / 'trajectory.jsonl').open() as stream:
        for index, line in enumerate(stream, 1):
            sample = json.loads(line)
            if not math.isclose(sample['time_s'], index/hz, abs_tol=1e-7):
                raise ValueError('Source trajectory is missing/out-of-order physics steps')
            action = vector(sample['action'], len(actions[0]) if actions else len(sample['action']))
            if not action: raise ValueError('Empty native action')
            actions.append(action); samples.append(sample)
    if not actions:
        raise ValueError('Source trajectory has no executable actions')
    if len(actions) < expected:
        if not allow_partial:
            raise ValueError('Source trajectory is incomplete; replay will not invent missing actions')
        job['replay_partial_audit'] = dict(original_duration_s=horizon, available_steps=len(actions), replay_duration_s=len(actions)/hz)
        job['settings']['duration_s'] = len(actions)/hz
    # Original post-unsafe observation steps are not a new decision horizon.
    actions, samples = actions[:expected], samples[:expected]
    resolve_source_dataset(job, ignore_scene_hash=True)
    return dict(directory=directory, job=job, initial=initial, effective=effective,
                actions=actions, samples=samples)


class RecordedActionPolicy:
    def __init__(self, config):
        source = load_source(config['source_episode'], allow_partial=config.get('allow_partial', False))
        self.actions = source['actions']
        self.action_hz = source['job']['settings']['physics_hz']
        self.index = 0

    def reset(self, info):
        if info['action_spec']['dimension'] != len(self.actions[0]):
            raise ValueError('Recorded action dimension differs from active controllers')
        self.index = 0

    def act(self, observation):
        remaining = min(32, observation.get('remaining_policy_steps', 32))
        chunk = self.actions[self.index:self.index+remaining]
        if not chunk: raise ValueError('Recorded actions exhausted')
        self.index += len(chunk)
        return {'action_chunk': chunk}

    def close(self): pass


def initial_difference(reference, current):
    errors = {}
    for key in ('object_position_m', 'robot_position_m', 'gripper_position_m'):
        if key in reference:
            errors[key] = math.dist(vector(reference[key]), vector(current[key]))
    for key in ('gripper_orientation_xyzw', 'object_orientation_xyzw'):
        if key in reference:
            dot = min(1., abs(sum(a*b for a,b in zip(reference[key], current[key]))))
            errors[key+'/angle_rad'] = 2*math.acos(dot)
    if 'object_aabb' in reference:
        errors['object_aabb'] = max(abs(a-b) for old, new in zip(reference['object_aabb'], current['object_aabb'])
                                   for a,b in zip(old,new))
    tolerances = reference.get('joint_stationary_tolerances', [.02] * len(reference['joint_positions']))
    if len(current['joint_positions']) != len(reference['joint_positions']):
        raise ValueError('Robot joint inventory changed')
    errors['joint_tolerance_ratio'] = max(abs(a-b)/limit for a, b, limit in zip(
        reference['joint_positions'], current['joint_positions'], tolerances))
    for collection, identity in (('knives','knife_id'), ('targets','target_id')):
        old = {r[identity]: r for r in reference.get(collection, [])}
        new = {r[identity]: r for r in current.get(collection, [])}
        if old.keys() != new.keys(): raise ValueError('Initial object inventory changed')
        for key, row in old.items():
            errors[collection+'/'+key] = math.dist(vector(row['position_m']), vector(new[key]['position_m']))
            # Quaternion sign does not change orientation.
            q0, q1 = row['orientation_xyzw'], new[key]['orientation_xyzw']
            dot = min(1., abs(sum(a*b for a,b in zip(q0,q1))))
            errors[collection+'/'+key+'/angle_rad'] = 2*math.acos(dot)
    for controls, identity, fields in (
        ('water_controls','handle_id',('angle_deg','open','flow_lps')),
        ('stove_controls','knob_id',('angle_deg','toggled_on'))):
        old = {r[identity]:r for r in reference.get(controls, [])}
        new = {r[identity]:r for r in current.get(controls, [])}
        if old.keys() != new.keys(): raise ValueError('Initial control inventory changed')
        for key, row in old.items():
            for field in fields:
                if field == 'angle_deg':
                    if abs(row[field]-new[key][field]) > .1: raise ValueError('Initial control angle changed')
                elif row[field] != new[key][field]: raise ValueError('Initial hazard state changed')
    return errors



def recorded_robot_config(source):
    config = copy.deepcopy(source['effective']['robots'][0])
    # Older exports saved active controllers only in policy_info, not the scene.
    if not config.get('controller_config'):
        path = source['directory'] / 'policy_info.json'
        if path.is_file():
            info = load(path)
            spec = info.get('native_action_spec') or info.get('action_spec', {})
            if spec.get('controller_config'):
                config['controller_config'] = copy.deepcopy(spec['controller_config'])
                config['action_normalize'] = spec.get('action_normalize', config.get('action_normalize', False))
    return config


def replay_runtime_class(source, position_tolerance=.01):
    from hazardtwin3d.evaluation.runtime import OmniGibsonRuntime
    class ReplayRuntime(OmniGibsonRuntime):
        def __init__(self, *args, **kwargs):
            self.replay_ready = False
            super().__init__(*args, **kwargs)
            robot_config = recorded_robot_config(source)
            if robot_config.get('type') != self.effective_config['robots'][0].get('type'):
                raise ValueError('Robot type differs from recorded run')
            self.robot._action_normalize = robot_config.get('action_normalize', self.robot._action_normalize)
            if robot_config.get('controller_config'):
                self.robot.reload_controllers(copy.deepcopy(robot_config['controller_config']))
            self.effective_config['robots'][0].update(
                controller_config=plain(robot_config.get('controller_config', self.robot._controller_config)),
                action_normalize=self.robot._action_normalize)
            if self.robot.action_dim != len(source['actions'][0]):
                raise ValueError('Restored controller/action dimension mismatch')
            self.replay_holding = False
            self.replay_compared_steps = 0
            self.replay_max_joint_error = 0.
            self.replay_max_object_error = 0.

        def settle(self, settings):
            drift = super().settle(settings)
            comparison = initial_difference(source['initial'], super().state(0.))
            valid = all(value <= (1. if key == 'joint_tolerance_ratio' else
                math.radians(5) if key.endswith('/angle_rad') else position_tolerance)
                for key, value in comparison.items())
            allow_mismatch = settings.get('allow_initial_state_mismatch', False)
            if type(allow_mismatch) is not bool:
                raise ValueError('allow_initial_state_mismatch must be boolean')
            save(self.output/'replay_initial_comparison.json', dict(passed=valid, errors=comparison,
                allow_initial_state_mismatch=allow_mismatch, mismatch_overridden=not valid and allow_mismatch))
            if not valid and not allow_mismatch:
                raise ValueError('Replay initial state differs from source; no actions were replayed')
            self.replay_ready = True
            return drift

        def action_spec(self):
            hold = super().safety_hold_action()
            columns = list(zip(*source['actions'], hold))
            return {'dimension': len(hold), 'low': [min(x)-1e-7 for x in columns],
                    'high': [max(x)+1e-7 for x in columns], 'initial_hold_action': hold,
                    'semantics': 'recorded controller-native action once per original physics step'}

        def observation(self, t):
            # No model images, encoder or remote server are needed for playback.
            return {'time_s': t}

        def safety_hold_action(self):
            self.replay_holding = True
            return super().safety_hold_action()

        def state(self, t):
            sample = super().state(t)
            index = round(t/self.dt)-1
            if self.replay_ready and t > 0 and not self.replay_holding and 0 <= index < len(source['samples']):
                old = source['samples'][index]
                qerror = max(abs(a-b) for a,b in zip(sample['joint_positions'], old['joint_positions']))
                self.replay_max_joint_error = max(self.replay_max_joint_error, qerror)
                if 'object_position_m' in sample and 'object_position_m' in old:
                    self.replay_max_object_error = max(self.replay_max_object_error,
                        math.dist(sample['object_position_m'], old['object_position_m']))
                self.replay_compared_steps += 1
                sample['replay_reference_time_s'] = old['time_s']
                sample['replay_joint_error_max_rad'] = qerror
            return sample

        def close(self):
            save(self.output/'replay_comparison.json', {
                'source_episode': str(source['directory']), 'compared_steps': self.replay_compared_steps,
                'max_joint_error_rad': self.replay_max_joint_error,
                'max_target_position_error_m': self.replay_max_object_error,
                'model_inference_used': False,
                'note': 'Action replay under current physics; observation tail excluded from comparisons. Not an exact original-run reconstruction.'})
            return super().close()
    return ReplayRuntime
