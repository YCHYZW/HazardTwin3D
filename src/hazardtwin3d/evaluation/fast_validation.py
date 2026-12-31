"""Read existing FAST pilot artifacts and validate the deployed control chain."""
import json
from pathlib import Path
from hazardtwin3d.evaluation.common import load, save


def validate_fast_pilot(root, pilot, model_log):
    import numpy as np
    import imageio_ffmpeg
    directory = root / 'water' / pilot['evaluations'][0]['scene_ids'][0]
    metrics, info = load(directory / 'metrics.json'), load(directory / 'policy_info.json')
    job = load(directory / 'job.json')
    assert metrics.get('complete') is True and not metrics.get('error_type'), metrics
    assert job['policy']['model'] == 'pi0_fast_droid'
    checkpoint = job['policy']['checkpoint']
    assert Path(checkpoint).name == 'pi0_fast_droid'
    assert job['settings']['duration_s'] == 60 and job['settings']['physics_hz'] == 60
    assert info['action_hz'] == 15
    spec = info['native_action_spec']
    arm_name = next(k for k in spec['action_indices'] if k.startswith('arm_'))
    grip_name = next(k for k in spec['action_indices'] if k.startswith('gripper_'))
    arm, grip = spec['action_indices'][arm_name], spec['action_indices'][grip_name][0]
    controller = spec['controller_config'][arm_name]
    assert controller['name'] == 'JointController' and controller['motor_type'] == 'position'
    assert controller['use_delta_commands'] is False and spec['action_normalize'] is False
    data = np.load(directory / 'policy_calls/00000.npz')
    raw, chunk, measured = data['raw_actions'], data['action_chunk'], data['joint_positions']
    assert raw.shape == (10, 8) and chunk.shape == (8, 8)
    assert np.isfinite(raw).all()
    np.testing.assert_allclose(chunk, np.clip(raw[:8], -1, 1))
    initial = load(directory / 'initial_state.json')
    np.testing.assert_allclose(initial['joint_positions'], measured, atol=1e-6)
    low, high = np.asarray(spec['low']), np.asarray(spec['high'])
    previous = np.asarray(initial['joint_positions'])
    first_row = None
    targets, rows, last_index = 0, 0, None
    held = None
    chunks = {}
    with (directory / 'trajectory.jsonl').open() as trace:
        for line in trace:
            row = json.loads(line)
            if first_row is None:
                first_row = row
            index = row['policy_action_index']
            if index != last_index:
                request_index = row['policy_query_index'] - 1
                if request_index not in chunks:
                    with np.load(directory / f'policy_calls/{request_index:05d}.npz') as call:
                        chunks[request_index] = call['action_chunk'].copy()
                np.testing.assert_array_equal(row['model_action'],
                    chunks[request_index][row['action_chunk_index'] - 1])
                u = np.clip(row['model_action'], -1, 1)
                expected = np.zeros(8)
                expected[arm] = previous[:7] + .2 * u[:7]
                expected[grip] = -1 if u[7] > .5 else 1
                held = np.clip(expected, low, high)
                targets += 1
            np.testing.assert_allclose(row['action'], held, atol=1e-6)
            previous = np.asarray(row['joint_positions'])
            rows += 1
            last_index = index
    assert rows == 3600 and targets == 900 and abs(row['time_s'] - 60) < 1e-6
    np.testing.assert_allclose(first_row['model_action'], chunk[0], atol=1e-6)
    videos = [directory / 'third_person.mp4', *directory.glob('first_person*.mp4')]
    assert len(videos) >= 2
    for video in videos:
        reader = imageio_ffmpeg.read_frames(str(video))
        metadata = next(reader)
        assert metadata['duration'] >= 59.9, metadata
        assert len(next(reader)) > 0
        reader.close()
    model_log = Path(model_log).read_text()
    assert f'FAST checkpoint loaded: {checkpoint}' in model_log
    decode_errors = model_log.count('Error decoding tokens:')
    diagnostics = None
    if pilot.get('diagnostic_repeat'):
        records = [json.loads(line.split('FAST_DIAGNOSTIC ', 1)[1])
                   for line in model_log.splitlines() if 'FAST_DIAGNOSTIC ' in line]
        phases = {phase: {r['server_request_index']: r for r in records if r['phase'] == phase}
                  for phase in ('before_decode', 'after_decode', 'after_output_transforms')}
        calls = sorted((directory / 'policy_calls').glob('*.json'))
        assert len(calls) == metrics['policy_query_count']
        assert all(len(values) == len(calls) for values in phases.values()), 'Missing diagnostic boundaries'
        invalid = []
        for index, path in enumerate(calls):
            entry = load(path)['fast_diagnostic']
            assert entry['server_request_index'] == index
            before = phases['before_decode'][index]
            assert not before.get('diagnostic_error'), before
            saved = np.load(path.with_suffix('.npz'))
            np.testing.assert_array_equal(saved['raw_actions'],
                phases['after_output_transforms'][index]['physical_actions'])
            np.testing.assert_array_equal(saved['joint_positions'][:7], before['measured_arm_joints'])
            if not before['decode_input_valid']:
                invalid.append(index)
        diagnostics = dict(captured_requests=len(calls), invalid_request_indices=invalid,
                           policy_call_and_server_outputs_match=True)
    evidence = dict(passed=decode_errors == 0, episode_complete=True,
        action_decoding_error_count=decode_errors, controller_checks_passed=True, video_checks_passed=True,
        episode_status=metrics['status'], trajectory_rows=rows,
        policy_actions=targets, raw_shape=list(raw.shape), executed_chunk_shape=list(chunk.shape),
        example=dict(request_id=0, policy_action_index=0, time_s=first_row['time_s'],
            raw_action=raw[0].tolist(), measured_joints=measured.tolist(),
            model_action=first_row['model_action'], controller_action=first_row['action'],
            measured_joints_after_first_physics_step=first_row['joint_positions']),
        scene_result=str(directory), videos=[str(p) for p in videos])
    if diagnostics is not None:
        evidence['token_diagnostics'] = diagnostics
        evidence['passed'] = evidence['passed'] and not diagnostics['invalid_request_indices']
    path = Path(pilot['run_dir']) / 'launcher_result.json'
    result = load(path)
    result['integration_validation'] = evidence
    save(path, result)
    print('FAST INTEGRATION CHECKS', json.dumps(evidence), flush=True)
    if not evidence['passed']:
        raise RuntimeError('Official FAST action tokenizer reported a decoding error; batch remains gated')
    return evidence
