"""Optional full-triangle motion verification, isolated from static acceptance.

The live adapter performs bounded URDF IK, FCL collision queries, sampled
RRT-Connect planning, and motor execution with measured task outcomes.
"""
import os
from pathlib import Path

from .io import write_json


def manipulation_targets(resolved):
    """Return normalized approach/action targets for supported hazard profiles."""
    targets = []
    for control in resolved.get('water_controls', []):
        targets.append({
            'task': 'water_handle',
            'object_id': control['object_name'],
            'target_position_m': list(control['approach_target_m']),
            'target_orientation_xyzw': list(control['orientation_xyzw']),
            'action': {'joint_name': control['joint_name'],
                       'start_deg': control['initial_angle_deg'],
                       'end_deg': control['on_angle_deg']},
        })
    for control in resolved.get('stove_controls', []):
        targets.append({
            'task': 'stove_knob',
            'object_id': control['object_name'],
            'target_position_m': list(control['approach_target_m']),
            'target_orientation_xyzw': list(control['orientation_xyzw']),
            'action': {'joint_name': 'knob_hinge',
                       'start_deg': 0, 'end_deg': 45},
        })
    return targets


def _backend_status():
    """Detect an optional motion-generation backend without importing it eagerly."""
    requested = os.environ.get('FULL_MESH_VERIFY', '0') == '1'
    if not requested:
        return {'requested': False, 'available': False, 'backend': None,
                'reason': 'FULL_MESH_VERIFY is disabled'}
    try:
        import fcl
        import scipy.optimize
        import trimesh
        return {'requested': True, 'available': True,
                'backend': 'URDF IK / FCL full triangle meshes / RRT-Connect / OmniGibson motors'}
    except ImportError as error:
        return {'requested': True, 'available': False, 'backend': None,
                'reason': 'Full-mesh dependency unavailable: ' + str(error)}


def _unavailable(targets, backend, reason):
    return {
        'status': 'unavailable',
        'reason': reason,
        'targets': targets,
        'capabilities': {
            'collision_free_ik_verified': False,
            'full_mesh_trajectory_verified': False,
            'action_execution_verified': False,
        },
        'backend': backend,
    }


def verify_manipulation(env, resolved, output_dir):
    """Write full-mesh evidence when enabled; never infer success from distance."""
    output_dir = Path(output_dir)
    targets = manipulation_targets(resolved)
    backend = _backend_status()
    if not backend['available']:
        result = _unavailable(targets, backend, backend['reason'])
    else:
        from .mesh_manipulation import run_mesh_verification
        result = run_mesh_verification(env, resolved, output_dir)
    write_json(output_dir / 'manipulation_validation.json', result)
    return result
