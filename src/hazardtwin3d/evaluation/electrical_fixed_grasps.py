"""One model-local grasp, shared by offline layout preparation and execution.

Annotations are geometric proposals, not certificates of a stable physical grasp.
The expert still verifies collisions, bilateral contact and a trial lift.
"""
from copy import deepcopy
import json
from pathlib import Path

CATALOG = Path(__file__).with_name('electrical_fixed_grasps.json')
REGION_LABELS = {
    'central_fixed_divider':'两个面包槽之间的固定隔梁',
    'latched_upper_handle':'与整机刚性连接的上部固定把手',
    'rear_motor_base_rim':'电机底座后侧边缘', 'rear_fixed_column':'后部固定立柱',
    'rear_fixed_base_rim':'后部固定底座边缘', 'rear_carry_handle':'后侧提手',
    'rear_handle':'后侧把手', 'rear_upper_chassis_corner':'机身后上方固定边角',
    'rear_upper_chassis_rim':'机身后上方固定边框', 'rear_lower_chassis_frame':'机身后下方固定框架',
    'rear_motor_housing_edge':'电机外壳后侧边缘', 'handle':'手柄', 'handle_bridge':'提手中段',
    'fixed_base_front_edge':'固定底座前缘', 'fixed_side_handle':'固定侧把手',
    'fixed_rear_handle':'固定后侧把手', 'rear_fixed_frame':'机身后侧固定框架',
    'lower_fixed_handle':'下部固定把手', 'fixed_upper_housing_neck':'上部固定外壳窄颈',
}


def model_grasp(category, model):
    entry = json.loads(CATALOG.read_text())['models'].get(f'{category}/{model}')
    return deepcopy(entry) if entry is not None else None


def values(value):
    import numpy as np
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value, dtype=float)


def fixed_grasp_candidate(annotation, scale, root_position, root_quaternion, *, max_width=.075):
    """Scale contact geometry, then rotate/translate from the live root frame.

    Robot finger length and approach distance are robot dimensions and are NOT
    scaled with the appliance. Panda's local Y axis is its jaw-closing axis.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    if annotation.get('frame') != 'unscaled_base_link':
        raise ValueError('Fixed electrical grasp must use unscaled_base_link coordinates')
    scale = values(scale)
    points = np.asarray(annotation['contact_points_m'], dtype=float)
    direction = np.asarray(annotation['approach_direction'], dtype=float)
    if (scale.shape != (3,) or np.any(scale <= 0) or points.shape != (2, 3)
            or direction.shape != (3,) or not np.all(np.isfinite(np.r_[scale, points.ravel(), direction]))):
        raise ValueError('Invalid fixed grasp geometry or instance scale')
    scaled = points * scale
    closing = scaled[1] - scaled[0]
    width = float(np.linalg.norm(closing))
    if width < .004:
        raise ValueError(f'Fixed grasp width {width:.4f} m is below the commanded minimum jaw gap .0040 m')
    if width + .004 > max_width:
        raise ValueError(f'Fixed grasp width {width:.4f} m plus clearance exceeds jaw limit {max_width:.4f} m; translating the appliance cannot fix its width')
    closing /= width
    approach = direction * scale
    approach -= closing * np.dot(closing, approach)
    length = float(np.linalg.norm(approach))
    if length < 1e-8:
        raise ValueError('Fixed grasp approach is parallel to jaw closure')
    approach /= length
    rotation = Rotation.from_quat(values(root_quaternion)).as_matrix()
    center = values(root_position) + rotation @ scaled.mean(axis=0)
    hand_rotation = rotation @ np.column_stack((np.cross(closing, approach), closing, approach))
    grasp = np.eye(4)
    grasp[:3, :3] = hand_rotation
    grasp[:3, 3] = center - hand_rotation[:, 2] * float(annotation.get('pinch_offset_m', .1034))
    pregrasp = grasp.copy()
    pregrasp[:3, 3] -= hand_rotation[:, 2] * float(annotation.get('approach_distance_m', .10))
    opening = {}
    if 'gripper_open_width_m' in annotation:
        opening['gripper_open_width_m'] = float(annotation['gripper_open_width_m'])
    if 'gripper_open_width_reference_scale' in annotation:
        # Some handles sit close to the housing. Preserve their annotated
        # approach gap relative to the model size along the closing axis.
        reference = float(annotation['gripper_open_width_reference_scale'])
        nominal = opening.get('gripper_open_width_m', float('nan'))
        if not np.isfinite(reference) or reference <= 0 or not np.isfinite(nominal) or nominal <= 0:
            raise ValueError('Scaled jaw opening requires a positive finite width and reference scale')
        closing_scale = width / float(np.linalg.norm(points[1] - points[0]))
        jaw_opening = nominal * closing_scale / reference
        if not width + .004 <= jaw_opening <= min(max_width, .08):
            raise ValueError('Scaled jaw opening does not cover grasp clearance within the jaw limit')
        opening['gripper_open_width_m'] = jaw_opening
    if annotation.get('approach_slot'):
        # Slot coordinates scale with the appliance, while Panda finger
        # thickness and the clearance margin remain robot/world dimensions.
        slot = annotation['approach_slot']
        closing_scale = width / float(np.linalg.norm(points[1] - points[0]))
        inner = float(slot['inner_half_width_m']) * closing_scale + float(slot['margin_m'])
        outer = (float(slot['outer_half_width_m']) * closing_scale
                 - float(slot['finger_outer_width_m']) - float(slot['margin_m']))
        if inner > outer:
            raise ValueError('Scaled grasp slots are too narrow for Panda fingers')
        jaw_opening = min(opening.get('gripper_open_width_m', .08), inner + outer)
        if jaw_opening < 2 * inner or not .004 <= jaw_opening <= .08:
            raise ValueError('Approach jaw opening does not clear the fixed divider')
        opening['gripper_open_width_m'] = jaw_opening
    return dict(name='fixed_model_grasp', template=annotation['region'], anchor_fraction=None,
                yaw_world_rad=None, pose=grasp, approach_pose=pregrasp,
                contact_points_world_m=(scaled @ rotation.T + values(root_position)).tolist(),
                contact_center_world_m=center.tolist(), grasp_width_m=width,
                annotation_status=annotation.get('annotation_status'),
                frame='unscaled_base_link', **opening)


def candidate_for_object(obj, profile):
    annotation = profile['fixed_grasp']
    position, quaternion = obj.root_link.get_position_orientation()
    candidate = fixed_grasp_candidate(annotation, obj.scale, position, quaternion,
                                     max_width=float(profile.get('max_jaw_opening_m', .075)))
    candidate['model_key'] = profile['fixed_grasp_model_key']
    return candidate


def fixed_waypoints(candidate, lift_m):
    lifted = candidate['pose'].copy()
    lifted[2, 3] += lift_m
    return [dict(stage='approach', pose=candidate['approach_pose'], close=False),
            dict(stage='grasp', pose=candidate['pose'], close=False),
            dict(stage='lift', pose=lifted, close=True)]


def transfer_waypoints(hand, object_bounds, sink_bounds):
    """Shared offline/live transfer: clear the rim, then center over the basin.

    Keep the hand orientation and the fixed hand/object transform unchanged.
    Bounds describe the object at the supplied hand pose (after trial lift).
    """
    import numpy as np
    lo, hi = np.asarray(object_bounds)
    slo, shi = np.asarray(sink_bounds)
    raised = hand.copy()
    raised[2, 3] += max(0., shi[2] + .04 - lo[2])
    above = raised.copy()
    above[:2, 3] += (slo[:2] + shi[:2] - lo[:2] - hi[:2]) / 2
    return [dict(stage='clear_rim', pose=raised, close=True),
            dict(stage='above_basin', pose=above, close=True)]
