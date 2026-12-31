"""Shared task framing, lens fitting and indoor camera position repair."""
import itertools
import math


def configure_scene_framing(resolved, catalog, profile="generic", observation=None, framing_priority=()):
    """Choose task bounds for every compiler/controller; fitting is profile-independent."""
    categories = {asset['id']: asset['category'] for asset in catalog['assets']}
    objects = resolved['objects']
    architecture = {'floor', 'ground', 'wall', 'ceiling', 'robotic_arm'}
    if resolved.get('human_risk'):
        critical = resolved['human_risk']['person_ids'] + resolved['human_risk']['knife_ids']
    elif resolved.get('hand_risk'):
        critical = resolved['hand_risk']['hand_ids'] + resolved['hand_risk']['knife_ids']
    elif resolved.get('falling_risk'):
        critical = list(resolved['falling_risk']['movable_ids']) + sorted(
            {binding['support_id'] for binding in resolved.get('falling_effects', [])})
    elif resolved.get('water_safety'):
        critical = [name for basin in resolved['water_safety']['basins']
                    for name in (basin['sink_id'], basin['water_id'], basin['faucet_id'])]
    elif resolved.get('electrical_hazard'):
        critical = [name for basin in resolved['electrical_hazard']['basins']
                    for name in [basin['sink_id'], basin['water_id'], *basin['appliance_ids']]]
    elif profile == 'kitchen_oil_fire':
        critical = [obj['id'] for obj in objects
                    if categories[obj['asset_ref']] in {'stove', 'pot', 'cooking_oil'}]
    else:
        critical = [obj['id'] for obj in objects
                    if categories[obj['asset_ref']] not in architecture and obj.get('object_type') != 'Robot']
    # Runtime always adds the actual native robot and physical knob bounds.
    robot_ids = {o['id'] for o in objects if o.get('object_type') == 'Robot'}
    critical += [r['object'] for r in resolved.get('relations', [])
                 if r['subject'] in robot_ids and r['predicate'] == 'supported_by'
                 and any(o['id'] == r['object'] and categories[o['asset_ref']]
                         in {'robot_pedestal', 'pedestal', 'robot_support', 'stand'} for o in objects)]
    resolved['frame_critical_objects'] = list(dict.fromkeys(critical))
    resolved['preserve_camera_if_visible'] = True
    observed = {obj['id']: obj for obj in (observation or {}).get('objects', [])}

    def importance(obj):
        box = observed.get(obj['id'], {}).get('bbox_norm_xyxy', [0, 0, 0, 0])
        area = max(0, box[2] - box[0]) * max(0, box[3] - box[1]) if isinstance(box, list) and len(box) == 4 else 0
        return obj['id'] in framing_priority, area

    resolved['frame_context_objects'] = [obj['id'] for obj in sorted(objects, key=importance, reverse=True)
        if obj['id'] in observed and categories[obj['asset_ref']] not in architecture
        and obj['id'] not in resolved['frame_critical_objects']][:12]
    return resolved


def cooking_bounds(bounds, category):
    low, high = [list(v) for v in bounds]
    if category == 'stove':
        # The reference frames the cooktop; including the oven feet forces a
        # distant floor-heavy composition and makes the pot unnecessarily small.
        low[2] = high[2] - 0.25 * (high[2] - low[2])
    return low, high


def fit_camera(camera, bounds, horizontal_aperture, aspect=1280 / 720, margin=0.85):
    points = [p for low, high in bounds for p in itertools.product(*zip(low, high))]
    if not points:
        return dict(camera)
    target = [(min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in range(3)]
    position = camera['position_m']
    delta = [target[i] - position[i] for i in range(3)]
    norm = math.sqrt(sum(x * x for x in delta))
    if norm < 0.01:
        raise ValueError('Camera is inside the critical object bounds')
    forward = [x / norm for x in delta]
    horizontal = math.hypot(forward[0], forward[1])
    if horizontal < 0.01:
        raise ValueError('Camera cannot look vertically down at all critical objects')
    right = [forward[1] / horizontal, -forward[0] / horizontal, 0]
    up = [-forward[2] * forward[0] / horizontal, -forward[2] * forward[1] / horizontal, horizontal]
    focal = float(camera.get('focal_length_mm', 20))
    for point in points:
        relative = [point[i] - position[i] for i in range(3)]
        depth = sum(relative[i] * forward[i] for i in range(3))
        if depth <= 0.05:
            raise ValueError('A critical object is behind or intersects the camera; replan placement')
        x = abs(sum(relative[i] * right[i] for i in range(3)))
        y = abs(sum(relative[i] * up[i] for i in range(3)))
        if x > 1e-6:
            focal = min(focal, margin * horizontal_aperture * depth / (2 * x))
        if y > 1e-6:
            focal = min(focal, margin * horizontal_aperture * depth / (2 * aspect * y))
    if focal < 8:
        raise ValueError('Critical objects need a lens wider than 8mm; move camera or objects')
    return {**camera, 'position_m': list(position), 'target_m': target, 'focal_length_mm': focal}


def guard_camera(camera, bounds, horizontal_aperture, aspect=1280 / 720, margin=0.95):
    """Keep the planned composition unless it clips required object bounds."""
    delta = [camera['target_m'][i] - camera['position_m'][i] for i in range(3)]
    norm = math.sqrt(sum(x * x for x in delta))
    horizontal = math.hypot(delta[0], delta[1])
    if norm > 0.01 and horizontal > 0.01:
        forward = [x / norm for x in delta]
        right = [delta[1] / horizontal, -delta[0] / horizontal, 0]
        up = [-forward[2] * delta[0] / horizontal, -forward[2] * delta[1] / horizontal, horizontal / norm]
        focal = float(camera.get('focal_length_mm', 20))
        fits = True
        for low, high in bounds:
            for point in itertools.product(*zip(low, high)):
                rel = [point[i] - camera['position_m'][i] for i in range(3)]
                depth = sum(rel[i] * forward[i] for i in range(3))
                x = abs(sum(rel[i] * right[i] for i in range(3)))
                y = abs(sum(rel[i] * up[i] for i in range(3)))
                if depth <= 0.05 or 2 * focal * max(x, aspect * y) > margin * horizontal_aperture * depth:
                    fits = False
        if fits:
            return dict(camera)
    return fit_camera(camera, bounds, horizontal_aperture, aspect)


def segment_hits_box(start, end, bounds, padding=0.02):
    """Conservative segment/AABB test, including a camera inside the box."""
    near, far = 0.0, 1.0
    for i in range(3):
        low, high = bounds[0][i] - padding, bounds[1][i] + padding
        delta = end[i] - start[i]
        if abs(delta) < 1e-10:
            if not low <= start[i] <= high:
                return False
            continue
        a, b = sorted(((low - start[i]) / delta, (high - start[i]) / delta))
        near, far = max(near, a), min(far, b)
        if near > far:
            return False
    return near < 0.995 and far >= 0


def camera_visibility(camera, targets, blockers):
    """Architectural visibility estimate; not a mesh or pixel visibility proof."""
    checks = []
    for name, (low, high) in targets.items():
        center = [(a + b) / 2 for a, b in zip(low, high)]
        samples = [center] + [[center[i] + (corner[i] - center[i]) * 0.7 for i in range(3)]
                              for corner in itertools.product(*zip(low, high))]
        hits = [[key for key, box in blockers.items()
                 if key != name and segment_hits_box(camera['position_m'], point, box)]
                for point in samples]
        fraction = sum(not hit for hit in hits) / len(hits)
        checks.append({'object_id': name, 'unblocked_fraction': fraction,
                       'blocking_objects': sorted({key for hit in hits for key in hit})})
    return {'method': 'architectural_aabb_segments', 'mesh_visibility_verified': False,
            'passed': all(item['unblocked_fraction'] >= 0.6 for item in checks), 'checks': checks}


def repair_camera_visibility(camera, targets, blockers, horizontal_aperture, floor_bounds=None,
                             required_bounds=None, preserve_camera=True, preferred_focal_length_mm=None):
    """Search nearby positions when framing or architectural visibility fails.

    Keep scene geometry intact. Bound the search to 2m and the existing floor,
    and refit the lens for every proposal. Reject rather than certify occlusion.
    """
    bounds = list(targets.values()) if required_bounds is None else required_bounds

    def evaluate(proposed):
        try:
            framing = guard_camera if preserve_camera else fit_camera
            framed = framing(proposed, bounds, horizontal_aperture)
        except ValueError as error:
            visibility = camera_visibility(proposed, targets, blockers)
            return proposed, {**visibility, 'passed': False, 'framing_passed': False,
                              'framing_error': str(error)}
        visibility = camera_visibility(framed, targets, blockers)
        return framed, {**visibility, 'framing_passed': True}

    proposed, initial = evaluate(camera)
    evidence = {'before': initial, 'candidates_checked': 1, 'adjusted': False}
    def preferred(proposal):
        return (preferred_focal_length_mm is None
                or proposal.get('focal_length_mm',20)>=preferred_focal_length_mm)

    fallback=(proposed,initial) if initial['passed'] else None
    if initial['passed'] and preferred(proposed):
        return proposed, {**evidence, 'adjusted': proposed != camera, 'after': initial}
    origin = camera['position_m']
    # Try retreating along the viewing direction first, then lateral alternatives.
    retreat = math.atan2(origin[1] - camera['target_m'][1], origin[0] - camera['target_m'][0])
    angles = [retreat] + [2 * math.pi * step / 16 for step in range(16)]
    for radius in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        for dz in (0, 0.25, -0.25, 0.5):
            for angle in angles:
                position = [origin[0] + radius * math.cos(angle),
                            origin[1] + radius * math.sin(angle), origin[2] + dz]
                if position[2] < 0.2:
                    continue
                if floor_bounds and any(not floor_bounds[0][i] + 0.1 <= position[i] <= floor_bounds[1][i] - 0.1 for i in (0, 1)):
                    continue
                if any(segment_hits_box(position, position, box, padding=0.08)
                       for box in list(blockers.values()) + bounds):
                    continue
                evidence['candidates_checked'] += 1
                proposed, visibility = evaluate({**camera, 'position_m': position})
                if visibility['passed']:
                    if preferred(proposed):
                        return proposed, {**evidence, 'adjusted': True, 'after': visibility,
                                          'translation_m': [position[i] - origin[i] for i in range(3)]}
                    if fallback is None or proposed['focal_length_mm']>fallback[0]['focal_length_mm']:
                        fallback=(proposed,visibility)
    if fallback is not None:
        proposed,visibility=fallback
        return proposed, {**evidence, 'adjusted': proposed!=camera, 'after': visibility,
                          'preferred_focal_length_unavailable': True,
                          'translation_m': [proposed['position_m'][i]-origin[i] for i in range(3)]}
    return camera, {**evidence, 'after': initial, 'repair_failed': True}
