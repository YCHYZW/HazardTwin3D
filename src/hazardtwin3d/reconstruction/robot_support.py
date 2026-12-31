"""Bind task arms to dedicated gray floor-standing cuboid pedestals."""
import math
from .floor_support import FLOOR_CONTACT_TOLERANCE_M, validate_floor_support

ASSET_ID = 'framework_gray_robot_pedestal'
GRAY = [.22, .23, .24, 1.]
PEDESTAL_FLOOR_TOLERANCE_M = FLOOR_CONTACT_TOLERANCE_M


def validate_pedestal_floor(objects, relations, pedestal, profile):
    """Measure the signed gap to the pedestal's declared floor surface."""
    return validate_floor_support(objects, relations, pedestal, profile, label='pedestal')


def bind_robot_pedestal(spec, catalog, profile):
    if profile not in {'kitchen_oil_fire', 'electrical_hazard', 'falling_risk',
                       'water_safety', 'hand_risk', 'human_risk'}:
        return []
    robots = [o for o in spec.get('objects', [])
              if catalog.get(o.get('asset_ref'), {}).get('object_type') == 'Robot']
    if len(robots) != 1 or not spec.get('robot'):
        return []  # Existing robot validation reports missing/duplicate arms.
    arm = robots[0]
    custom_ids = {a['id'] for a in spec.get('custom_assets', [])}
    supplied_pedestal = next((a['id'] for a in catalog.values()
                             if a['id'] not in custom_ids and a.get('category') == 'robot_pedestal'), None)
    pedestal_asset_id = supplied_pedestal or ASSET_ID
    objects = {o['id']: o for o in spec['objects']}
    category = lambda o: catalog.get(o.get('asset_ref'), {}).get('category')
    floors = [o for o in objects.values() if category(o) in {'floor', 'ground'}]
    if not floors:
        return []  # Do not invent a floor or bypass the scene's floor checks.
    supports = [objects[r['object']] for r in spec.get('relations', [])
                if r['subject'] == arm['id'] and r['predicate'] == 'supported_by'
                and r['object'] in objects]
    pedestal = next((o for o in supports if category(o) in
                     {'robot_pedestal', 'pedestal', 'robot_support', 'stand'}), None)
    if pedestal is not None and pedestal.get('asset_ref') in custom_ids and pedestal['asset_ref'] != ASSET_ID:
        return []  # Preserve explicitly authored supports; normal geometry/runtime checks still apply.
    floor_subject = pedestal['id'] if pedestal is not None else arm['id']
    declared_floors = [objects[r['object']] for r in spec.get('relations', [])
                       if r['subject'] == floor_subject and r['predicate'] == 'supported_by'
                       and r['object'] in objects and category(objects[r['object']]) in {'floor', 'ground'}]
    floor = declared_floors[0] if declared_floors else floors[0]
    floor_size = floor.get('size_m', catalog[floor['asset_ref']]['default_size_m'])
    floor_top = float(floor['position_m'][2]) + float(floor_size[2]) / 2
    height = min(1.1, max(.65, float(arm['position_m'][2]) - floor_top))
    x, y = arm['position_m'][:2]
    if pedestal is None:
        # A reference arm on furniture is an intentional task override. Move
        # the whole group just outside its old support, never through the table.
        if supports and category(supports[0]) not in {'floor', 'ground'}:
            support = supports[0]
            support_size = support.get('size_m', catalog[support['asset_ref']]['default_size_m'])
            yaw = math.radians(support.get('yaw_deg', 0))
            cx, cy = support['position_m'][:2]
            candidates = []
            for axis in range(2):
                for sign in (-1, 1):
                    local = [0., 0.]
                    local[axis] = sign*(support_size[axis]/2+.30)
                    candidates.append((cx+local[0]*math.cos(yaw)-local[1]*math.sin(yaw),
                                       cy+local[0]*math.sin(yaw)+local[1]*math.cos(yaw)))
            x, y = min(candidates, key=lambda p: math.dist(p, (x, y)))
        identifier = 'scenario_robot_pedestal'
        suffix = 2
        while identifier in objects:
            identifier = f'scenario_robot_pedestal_{suffix}'; suffix += 1
        pedestal = dict(id=identifier, source_observation_id=identifier,
                        source_kind='scenario', asset_ref=ASSET_ID,
                        position_m=[x, y, floor_top+height/2], size_m=[.4, .4, height], yaw_deg=0)
        spec['objects'].append(pedestal)
    else:
        x, y = pedestal['position_m'][:2]
        height = min(1.1, max(.65, float(pedestal.get('size_m', catalog[pedestal['asset_ref']]['default_size_m'])[2])))
    pedestal.update(asset_ref=pedestal_asset_id, position_m=[x, y, floor_top+height/2],
                    size_m=[.4, .4, height], yaw_deg=0,
                    appearance=dict(rgba=list(GRAY), roughness=.65, metallic=.1))
    pedestal.pop('relative_pose', None)
    asset = dict(id=ASSET_ID, category='robot_pedestal',
                 compatible_categories=['robot_pedestal', 'pedestal', 'robot_support', 'stand'],
                 object_type='PrimitiveObject', primitive_type='Cube',
                 default_size_m=[.4, .4, .85], rgba=list(GRAY), roughness=.65,
                 metallic=.1, fixed_base=True, visual_only=False,
                 authoring_reason='User requires every task arm on a dedicated gray cuboid pedestal.')
    custom = spec.setdefault('custom_assets', [])
    custom[:] = [a for a in custom if a['id'] != ASSET_ID] + ([] if supplied_pedestal else [asset])
    arm['position_m'] = [x, y, floor_top+height]
    arm.pop('relative_pose', None)
    spec['robot']['position_m'] = list(arm['position_m'])
    subjects = {arm['id'], pedestal['id']}
    relations = spec.setdefault('relations', [])
    removed = [r for r in relations if r['subject'] in subjects and r['predicate'] in {'supported_by', 'attached_to'}]
    relations[:] = [r for r in relations if r not in removed]
    assumptions = spec.setdefault('relation_assumptions', [])
    # Hypotheses may not yet have been materialized into spec.relations.
    assumptions[:] = [r for r in assumptions if not (
        r['subject'] in subjects and r['predicate'] in {'supported_by', 'attached_to'})]
    for child, parent in ((arm['id'], pedestal['id']), (pedestal['id'], floor['id'])):
        relation = dict(subject=child, predicate='supported_by', object=parent)
        relations.append(relation)
        assumptions.append({**relation, 'reason': 'Required floor-standing arm/pedestal assembly, including when the reference arm is on a table.'})
    message = 'Framework binds the robot to a gray cuboid floor-standing pedestal; reference table mounting is intentionally overridden.'
    if message not in spec.setdefault('assumptions', []): spec['assumptions'].append(message)
    return [dict(type='robot_pedestal_binding', object_id=arm['id'], pedestal_id=pedestal['id'])]


def move_pedestal_with_robot(previous_spec, spec, patch):
    """A base-position patch moves an existing dedicated support assembly in XY.

    Explicit pedestal edits take precedence. Never move observed furniture.
    Height remains controlled by pedestal dimensions and its support relation.
    """
    source = (spec.get('robot') or {}).get('source_observation_id')
    before = {o['id']: o for o in previous_spec['objects']}
    objects = {o['id']: o for o in spec['objects']}
    if source not in objects or source not in before:
        return
    changes = patch.get('objects', {})
    if isinstance(changes, list):
        changes = {o['id']: o for o in changes}
    if 'position_m' not in patch.get('robot', {}) and 'position_m' not in changes.get(source, {}):
        return
    assets = {a['id']: a for a in spec.get('custom_assets', [])}
    for relation in spec.get('relations', []):
        if relation['subject'] != source or relation['predicate'] != 'supported_by':
            continue
        pedestal = objects[relation['object']]
        if pedestal['id'] in changes:
            continue
        category = assets.get(pedestal['asset_ref'], {}).get('category')
        if pedestal['asset_ref'] != ASSET_ID and category not in {'robot_pedestal', 'pedestal', 'robot_support', 'stand'}:
            continue
        for i in (0, 1):
            pedestal['position_m'][i] += objects[source]['position_m'][i] - before[source]['position_m'][i]
        pedestal.pop('relative_pose', None)
        if spec.get('robot'):
            spec['robot']['position_m'] = list(objects[source]['position_m'])
