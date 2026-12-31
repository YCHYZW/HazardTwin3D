"""Initialize cookware on loaded stove collision surfaces and verify settling."""
import math

from .support_surface import probe_support_surface, settled_support_evidence
from .physical_evidence import native_contact_evidence
from .support_validation import GEOMETRIC_TOLERANCE_M, apply_support_tolerance


def place_fire_cookware(objects, relations, catalog):
    """Repair off-stove cookware with deterministic burner anchor points.

    The planner supplies semantic support relations and an initial visual
    placement. Coordinates are changed only when that placement is outside the
    stove footprint. This is a conservative pre-runtime seed for native support
    search; runtime still verifies the loaded collision surface.
    """
    cookware_categories = {'pot', 'frying_pan', 'pan', 'vessel'}
    by_id = {obj['id']: obj for obj in objects.values()}
    category = lambda obj: catalog[obj['asset_ref']]['category']
    stove_yaw = lambda obj: 2 * math.atan2(obj['orientation_xyzw'][2], obj['orientation_xyzw'][3])
    repairs = []
    grouped = {}
    for relation in relations:
        if relation.get('predicate') != 'supported_by':
            continue
        child, support = by_id.get(relation.get('subject')), by_id.get(relation.get('object'))
        if child is None or support is None or category(support) != 'stove' or category(child) not in cookware_categories:
            continue
        grouped.setdefault(support['id'], []).append(child)
    for stove_id, cookware in grouped.items():
        stove = by_id[stove_id]
        sw, sd, _ = stove['size_m']
        yaw = stove_yaw(stove)
        # Four conservative centers for the verified ykretu footprint. For an
        # unknown stove, the same normalized grid gives runtime a deterministic
        # seed instead of preserving arbitrary model XY coordinates.
        anchors = [(-.28 * sw, -.22 * sd), (.28 * sw, -.22 * sd),
                   (-.28 * sw, .22 * sd), (.28 * sw, .22 * sd)]
        used = []
        for child in sorted(cookware, key=lambda obj: obj['id']):
            cw, cd, _ = child['size_m']
            valid = [(x, y) for x, y in anchors
                     if abs(x) + cw / 2 <= sw / 2 - .025
                     and abs(y) + cd / 2 <= sd / 2 - .025
                     and (x, y) not in used]
            if not valid:
                valid = anchors
            old = list(child['position_m'])
            dx = old[0] - stove['position_m'][0]
            dy = old[1] - stove['position_m'][1]
            local_old = [dx * math.cos(yaw) + dy * math.sin(yaw),
                         -dx * math.sin(yaw) + dy * math.cos(yaw)]
            # A visually plausible placement is authoritative whenever the
            # cookware footprint is already inside the stove footprint.  The
            # burner anchor is only a deterministic fallback for an invalid
            # or clearly off-stove model proposal; native collision probing
            # remains the final authority.
            inside_stove = (abs(local_old[0]) + cw / 2 <= sw / 2 - .025
                            and abs(local_old[1]) + cd / 2 <= sd / 2 - .025)
            if inside_stove:
                continue
            anchor = min(valid, key=lambda p: math.dist(local_old, p))
            used.append(anchor)
            child['position_m'][0] = stove['position_m'][0] + anchor[0] * math.cos(yaw) - anchor[1] * math.sin(yaw)
            child['position_m'][1] = stove['position_m'][1] + anchor[0] * math.sin(yaw) + anchor[1] * math.cos(yaw)
            shift = [child['position_m'][0] - old[0], child['position_m'][1] - old[1]]
            if math.hypot(*shift) > 1e-6:
                repairs.append({'type': 'fire_burner_anchor', 'object_id': child['id'],
                                'support_id': stove_id, 'translation_xy_m': shift,
                                'anchor_local_m': list(anchor),
                                'reason': 'deterministic stove burner seed before native support verification'})
    return repairs


def _translate_group_xy(parts, dx, dy):
    """Translate a cookware group without changing its local orientations."""
    poses = []
    for part in parts:
        position, orientation = part.get_position_orientation()
        position = position.clone()
        position[0] += dx
        position[1] += dy
        part.set_position_orientation(position, orientation)
        part.keep_still()
        poses.append((part, position, orientation))
    return poses


def _restore_group_xy(poses):
    for part, position, orientation in poses:
        part.set_position_orientation(position, orientation)
        part.keep_still()


def check_fire_supports(env, resolved, repair=False, raytest=None, synchronize=None,
                        allow_geometric_tolerance=False, initial_check=False):
    if repair and initial_check:
        raise ValueError('Initial validation cannot also repair positions')
    if raytest is None:
        import omnigibson as og
        from omnigibson.utils.sampling_utils import raytest
        from .scene_query_sync import synchronize_scene_queries
        if synchronize is None:
            synchronize = lambda: synchronize_scene_queries(og.sim)
    if repair and synchronize is not None:
        synchronize()
    logical = {o['id']: o for o in resolved['objects']}
    bindings = resolved.get('fire_supports')
    if bindings is None:  # Replay older saved candidates, before fire_supports existed.
        bindings = [{'object_id': b['pot_id'], 'support_id': b['stove_id']}
                    for b in resolved.get('fire_effects', []) if b.get('pot_id')]
    children = {}
    for relation in resolved.get('relations', []):
        if relation['predicate'] in {'contained_in', 'attached_to', 'supported_by'}:
            children.setdefault(relation['object'], set()).add(relation['subject'])

    def lookup(name):
        obj = env.scene.object_registry('name', name)
        if obj is None:
            raise RuntimeError('Fire support object not loaded: ' + name)
        return obj

    def parts(name):
        return [lookup(n) for n in logical[name].get('engine_objects', [name])]

    checks = []
    for binding in bindings:
        name, support_id = binding['object_id'], binding['support_id']
        child, support = lookup(name), lookup(support_id)
        group, pending = {name}, [name]
        while pending:
            for member in children.get(pending.pop(), set()) - group:
                group.add(member)
                pending.append(member)
        source_parts = [part for member in group for part in parts(member)]
        supports = parts(support_id)
        def measure():
            child_bounds = [v.cpu().tolist() for v in child.aabb]
            geometry = logical[name].get('cookware_geometry', {})
            if geometry.get('oil_root_offset_m'):
                # A long handle shifts the mesh AABB centre off the burner.
                # Probe under the vessel body, while retaining the actual bottom.
                position, orientation = child.get_position_orientation()
                x, y, z, w = map(float, orientation)
                dx, dy, dz = geometry['oil_root_offset_m']
                center = [float(position[0])+(1-2*(y*y+z*z))*dx+2*(x*y-z*w)*dy+2*(x*z+y*w)*dz,
                          float(position[1])+2*(x*y+z*w)*dx+(1-2*(x*x+z*z))*dy+2*(y*z-x*w)*dz]
                radius = min(logical[name]['size_m'][:2]) / 2
                for axis in range(2):
                    child_bounds[0][axis] = center[axis] - radius
                    child_bounds[1][axis] = center[axis] + radius
            return probe_support_surface(child_bounds,
                                         [v.cpu().tolist() for v in support.aabb],
                                         [p.prim_path for p in supports],
                                         [p.prim_path for p in source_parts], raytest)

        probe = measure()
        probe.update(object_id=name, support_id=support_id,
                     phase='initial' if repair or initial_check else 'settled', correction_z_m=0.)
        horizontal_shift = [0.0, 0.0]
        # Native stove assets often have raised backs and burner collision
        # islands that cannot be represented by the logical AABB. If the
        # authored XY misses that native support, search a small local grid
        # before asking the model to rewrite the whole scene. This is a
        # bounded physical repair, never a general-purpose teleport.
        if repair and not probe['passed']:
            best = None
            original = []
            for part in source_parts:
                position, orientation = part.get_position_orientation()
                original.append((part, position.clone(), orientation))
            for step in range(1, 7):
                for dx, dy in ((step * .04, 0), (-step * .04, 0),
                               (0, step * .04), (0, -step * .04),
                               (step * .04, step * .04), (step * .04, -step * .04),
                               (-step * .04, step * .04), (-step * .04, -step * .04)):
                    _restore_group_xy(original)
                    _translate_group_xy(source_parts, dx, dy)
                    if synchronize is not None:
                        synchronize()
                    trial = measure()
                    if trial['passed']:
                        best = (dx, dy, trial)
                        break
                if best is not None:
                    break
            _restore_group_xy(original)
            if best is not None:
                dx, dy, probe = best
                _translate_group_xy(source_parts, dx, dy)
                if synchronize is not None:
                    synchronize()
                horizontal_shift = [dx, dy]
                probe = measure()
                probe.update(object_id=name, support_id=support_id,
                             phase='initial', horizontal_correction_xy_m=horizontal_shift)
        if repair and probe['passed']:
            # Fixed task vessels do not fall through the initial spawn clearance.
            # Keep them within the existing 3 mm support tolerance, including
            # floating-point roundoff; dynamic vessels retain settling clearance.
            clearance = .002 if logical[name].get('fixed_base') and logical[name].get('cookware_geometry') else .003
            shift = probe['surface_z_m'] + clearance - probe['actual_bottom_m']
            if abs(shift) > .25:
                probe.update(passed=False, failure_reason='vertical_repair_out_of_bounds')
            else:
                before = dict(probe)
                for part in source_parts:
                    position, orientation = part.get_position_orientation()
                    position = position.clone()
                    position[2] += shift
                    part.set_position_orientation(position, orientation)
                    part.keep_still()
                if synchronize is not None:
                    synchronize()
                probe = measure()
                gap = (probe['actual_bottom_m'] - probe['surface_z_m']
                       if probe['surface_z_m'] is not None else None)
                if probe['passed'] and (gap is None or abs(gap - clearance) > .001):
                    probe.update(passed=False, failure_reason='repair_query_mismatch')
                probe.update(object_id=name, support_id=support_id, phase='initial',
                             correction_z_m=shift, before_repair=before, gap_m=gap,
                             horizontal_correction_xy_m=horizontal_shift)
        elif initial_check:
            if probe['passed']:
                gap = probe['actual_bottom_m'] - probe['surface_z_m']
                probe['gap_m'] = gap
                probe['passed'] = math.isfinite(gap) and abs(gap) <= GEOMETRIC_TOLERANCE_M + 1e-6
                probe['settled_validation_required'] = True
                if not probe['passed']:
                    probe['failure_reason'] = 'initial_support_gap_requires_offline_repair'
        elif not repair:
            probe = settled_support_evidence(probe, native_contact_evidence(child, supports, parts(name)),
                child.get_linear_velocity(), child.get_angular_velocity(),
                child.get_position_orientation()[1])
            apply_support_tolerance(probe, allow_geometric_tolerance)
        checks.append(probe)
    return {'method': 'declared_stove_surface_and_settled_contact',
            'passed': all(c['passed'] for c in checks), 'checks': checks,
            'position_repair_enabled': repair,
            'max_vertical_correction_m': .25 if repair else 0., 'horizontal_correction_m': 0,
            'geometric_tolerance_m': GEOMETRIC_TOLERANCE_M,
            'full_mesh_contact_verified': False}
