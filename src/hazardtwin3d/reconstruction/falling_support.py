"""Measure declared supports using loaded collision surfaces, only for falling tasks."""
import math
from .support_validation import GEOMETRIC_TOLERANCE_M, apply_support_tolerance


def apply_reviewed_mass(obj, mass_kg):
    """Scale physical-link masses together for an explicitly reviewed scene prop."""
    mass_kg = float(mass_kg)
    if obj.fixed_base or not math.isfinite(mass_kg) or not .001 <= mass_kg <= 1000:
        raise ValueError('Reviewed mass requires a free body and finite positive kilograms')
    links = {name: link for name, link in obj.links.items() if link.has_collision_meshes}
    before = {name: float(link.mass) for name, link in links.items()}
    if not before or any(not math.isfinite(value) or value <= 0 for value in before.values()):
        raise ValueError('Cannot redistribute invalid physical-link masses')
    total = sum(before.values())
    for name, link in links.items():
        link.density = 0.
        link.mass = mass_kg * before[name] / total
    after = {name: float(link.mass) for name, link in links.items()}
    if not math.isclose(sum(after.values()), mass_kg, rel_tol=1e-5, abs_tol=1e-6):
        raise RuntimeError('Native object did not retain the reviewed mass')
    return dict(before_kg=before, after_kg=after, total_before_kg=total,
                total_after_kg=sum(after.values()))


def apply_falling_physics(env, resolved):
    """Scene-local finite damping/solver settings for diagnosed loose-body jitter."""
    from pxr import PhysxSchema
    records = []
    movable = {b['object_id'] for b in resolved.get('falling_effects', [])}
    for name, settings in resolved.get('falling_physics', {}).items():
        if name not in movable:
            raise ValueError('Physics adjustment must name a declared falling body: '+name)
        obj = env.scene.object_registry('name', name)
        if obj is None or obj.fixed_base:
            raise ValueError('Falling physics adjustment requires a dynamic object: '+name)
        angular = settings.get('angular_damping', .5)
        linear = settings.get('linear_damping', .04)
        position_iterations = settings.get('solver_position_iterations', 16)
        velocity_iterations = settings.get('solver_velocity_iterations', 4)
        if (type(position_iterations) is not int or not 1 <= position_iterations <= 128
                or type(velocity_iterations) is not int or not 1 <= velocity_iterations <= 32):
            raise ValueError('Falling solver iterations must be integers within 1..128 / 1..32')
        if not (math.isfinite(angular) and 0 <= angular <= 2 and math.isfinite(linear) and 0 <= linear <= .2):
            raise ValueError('Invalid finite falling damping')
        for link in obj.links.values():
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(link.prim)
            api.CreateAngularDampingAttr(float(angular))
            api.CreateLinearDampingAttr(float(linear))
            api.CreateSolverPositionIterationCountAttr(position_iterations)
            api.CreateSolverVelocityIterationCountAttr(velocity_iterations)
        mass_record = apply_reviewed_mass(obj, settings['mass_kg']) if 'mass_kg' in settings else None
        records.append(dict(object_id=name, angular_damping=angular, linear_damping=linear,
                            solver_position_iterations=position_iterations, solver_velocity_iterations=velocity_iterations,
                            fixed_base=False, reviewed_mass=mass_record))
    return records


def observe_falling_contacts(env, resolved):
    """Keep loose task bodies reporting real contacts during the stable window.

    PhysX stops emitting contact reports for sleeping bodies. Disabling sleep
    during this observation does not pin their pose or suppress their motion.
    Return thresholds so callers can restore normal sleeping after validation.
    """
    previous = []
    for binding in resolved.get('falling_effects', []):
        obj = env.scene.object_registry('name', binding['object_id'])
        if obj is None:
            raise RuntimeError('Falling contact object not loaded: ' + binding['object_id'])
        previous.append((obj, obj.sleep_threshold))
        obj.sleep_threshold = 0.
        obj.wake()
    return previous


def support_probe(bounds, support_bounds, support_paths, ignore_paths, raytest, above_paths=(), extra_samples=False):
    """Five local rays; never substitute another object for the declared support."""
    low, high = bounds
    cx, cy = [(low[i] + high[i]) / 2 for i in (0, 1)]
    dx, dy = [(high[i] - low[i]) * .2 for i in (0, 1)]
    samples = []
    points=[(cx,cy),(cx-dx,cy-dy),(cx-dx,cy+dy),(cx+dx,cy-dy),(cx+dx,cy+dy)]
    if extra_samples:
        points.extend([(cx-dx,cy),(cx+dx,cy),(cx,cy-dy),(cx,cy+dy)])
    for x, y in points:
        hits = raytest([x, y, low[2]+.03], [x, y, min(low[2], support_bounds[0][2])-.05], only_closest=False)
        def belongs(hit, paths):
            return any(str(hit.get(key, '')).startswith(path + '/') or str(hit.get(key, '')) == path
                       for key in ('rigidBody', 'collision') for path in paths)
        # A plate resting ON a thin mat is above its bottom, not between the
        # mat and table. Do not let that plate occlude the support probe.
        # Keep intervening geometry at/below the bottom visible to the check.
        hits = sorted((h for h in hits if h.get('hit') and not belongs(h, ignore_paths)
                       and not (belongs(h, above_paths)
                                and float(h['position'][2]) > low[2] + GEOMETRIC_TOLERANCE_M)),
                      key=lambda h: float(h['distance']))
        hit = hits[0] if hits else {}
        valid = bool(hit and belongs(hit, support_paths) and float(hit['normal'][2]) >= .85)
        samples.append({'xy_m': [x, y], 'valid': valid, 'hit_path': str(hit.get('rigidBody', '')),
                        'surface_z_m': float(hit['position'][2]) if hit else None,
                        'normal_z': float(hit['normal'][2]) if hit else None})
    heights = [s['surface_z_m'] for s in samples if s['valid']]
    level = len(heights) >= 3 and max(heights)-min(heights) <= .03
    points = [s['xy_m'] for s in samples if s['valid']]
    angles = sorted(math.atan2(y-cy, x-cx) for x, y in points
                    if math.dist([x, y], [cx, cy]) > 1e-9)
    bracketed = (dx > 0 and dy > 0 and len(angles) >= 3
                 and max(b-a for a, b in zip(angles, angles[1:]+[angles[0]+2*math.pi])) < math.pi-1e-6)
    valid = level and bracketed
    return {'passed': valid, 'samples': samples, 'valid_sample_count': len(heights),
            'failure_reason': None if valid else ('insufficient_declared_support_hits' if len(heights) < 3
                else 'uneven_support_surface' if not level else 'unstable_support_patch'),
            'actual_bottom_m': low[2],
            'surface_z_m': max(heights) if heights else None}


def check_falling_supports(env, resolved, repair=False, raytest=None, sync_query=None,
                           allow_geometric_tolerance=False, extra_support_samples=False,
                           max_translation_m=None, preserve_seated=False, initial_check=False):
    """Bounded Z-only initialization; after settling require contact and low speed."""
    if repair and initial_check:
        raise ValueError('Initial validation cannot also repair positions')
    if raytest is None:
        from omnigibson.utils.sampling_utils import raytest
        if repair and sync_query is None:
            import omnigibson as og
            from .scene_query_sync import synchronize_scene_queries
            sync_query = lambda: synchronize_scene_queries(og.sim)
    if max_translation_m is not None and (
            not math.isfinite(max_translation_m) or max_translation_m <= 0):
        raise ValueError('max_translation_m must be positive and finite')
    # Limit endpoint displacement from the pre-repair position, not travel
    # distance. A child may move back towards its origin after its support moves.
    translation_used = {}
    initial_positions = {}
    def permitted(parts, delta, positions=None):
        if max_translation_m is None:
            return True
        for part in parts:
            current = (positions[part.prim_path] if positions is not None
                       else part.get_position_orientation()[0])
            destination = [float(current[i]) + delta[i] for i in range(3)]
            if math.dist(initial_positions[part.prim_path], destination) > max_translation_m + 1e-9:
                return False
        return True
    def record_translation(parts):
        for part in parts:
            position = part.get_position_orientation()[0]
            translation_used[part.prim_path] = math.dist(
                initial_positions[part.prim_path], [float(v) for v in position])
    logical = {o['id']: o for o in resolved['objects']}
    bindings = {b['object_id']: b for b in resolved.get('falling_effects', [])}
    children = {}
    for relation in resolved.get('relations', []):
        if relation['predicate'] in ('supported_by', 'contained_in'):
            children.setdefault(relation['object'], set()).add(relation['subject'])
    for name, binding in bindings.items():
        children.setdefault(binding['support_id'], set()).add(name)
    checks, visited, visiting = [], set(), set()
    def lookup(name):
        obj = env.scene.object_registry('name', name)
        if obj is None:
            raise RuntimeError(f'Falling support object not loaded: {name}')
        return obj
    def bounds(obj):
        return [v.cpu().tolist() for v in obj.aabb]
    def descendants(name):
        result, pending = set(), list(children.get(name, ()))
        while pending:
            child = pending.pop()
            if child in result or child == name:
                continue
            result.add(child)
            pending.extend(children.get(child, ()))
        return result
    def parts_for(names):
        result = []
        seen = set()
        for logical_name in names:
            for part_name in logical[logical_name].get('engine_objects', [logical_name]):
                part = lookup(part_name)
                if part.prim_path not in seen:
                    seen.add(part.prim_path)
                    result.append(part)
        return result
    if repair and sync_query is not None:
        sync_query()
    if repair:
        repair_names = set(bindings)
        for name in bindings:
            repair_names.update(descendants(name))
        for part in parts_for(repair_names):
            initial_positions[part.prim_path] = [float(v) for v in part.get_position_orientation()[0]]
    def visit(name):
        if name in visited:
            return
        if name in visiting:
            raise RuntimeError('Cyclic falling support chain: ' + name)
        visiting.add(name)
        b = bindings[name]
        support_id = b['support_id']
        if support_id in bindings:
            visit(support_id)
        source, support = lookup(name), lookup(support_id)
        parts = [lookup(n) for n in logical[name].get('engine_objects', [name])]
        support_parts = [lookup(n) for n in logical[support_id].get('engine_objects', [support_id])]
        ignored = [p.prim_path for p in parts]
        # Other task props are checked separately, not support geometry. Keep them
        # visible to the ray so an intervening object cannot masquerade as support.
        ignored += [lookup(n).prim_path for v in bindings.values() for n in v.get('fragment_ids', [])]
        above = descendants(name)
        above_paths = [lookup(part).prim_path for child in above
                       for part in logical[child].get('engine_objects', [child])]
        def measure():
            return support_probe(bounds(source), bounds(support), [p.prim_path for p in support_parts],
                                 ignored, raytest, above_paths=above_paths,extra_samples=extra_support_samples)
        report = measure()
        report.update(object_id=name, support_id=support_id, phase='initial' if repair or initial_check else 'settled')
        report['correction_z_m'] = 0.
        horizontal_shift = [0.0, 0.0]
        # Keep an authored placement when its declared support is valid. When
        # the footprint is just off an edge, use the same bounded deterministic
        # XY search as fire support instead of asking the model to guess a new
        # coordinate. Move a support stack together and leave native collision
        # probing as the authority.
        if repair and not report['passed']:
            moved_parts = parts_for({name, *above})
            original = []
            for part in moved_parts:
                position, orientation = part.get_position_orientation()
                original.append((part, position.clone(), orientation))
            trial_origins = {part.prim_path: position for part, position, _ in original}
            best = None
            search_step = min(.04, max_translation_m / 6) if max_translation_m is not None else .04
            for step in range(1, 7):
                candidates = ((step * search_step, 0), (-step * search_step, 0),
                              (0, step * search_step), (0, -step * search_step),
                              (step * search_step, step * search_step), (step * search_step, -step * search_step),
                              (-step * search_step, step * search_step), (-step * search_step, -step * search_step))
                for dx, dy in candidates:
                    if not permitted(moved_parts, (dx, dy, 0.), trial_origins):
                        continue
                    for part, position, orientation in original:
                        moved = position.clone()
                        moved[0] += dx
                        moved[1] += dy
                        part.set_position_orientation(moved, orientation)
                        part.keep_still()
                    if sync_query is not None:
                        sync_query()
                    trial = measure()
                    if trial['passed']:
                        best = (dx, dy)
                        break
                if best is not None:
                    break
            for part, position, orientation in original:
                part.set_position_orientation(position, orientation)
                part.keep_still()
            if sync_query is not None:
                sync_query()
            if best is not None:
                dx, dy = best
                for part, position, orientation in original:
                    moved = position.clone()
                    moved[0] += dx
                    moved[1] += dy
                    part.set_position_orientation(moved, orientation)
                    part.keep_still()
                if sync_query is not None:
                    sync_query()
                record_translation(moved_parts)
                horizontal_shift = [dx, dy]
                report = measure()
                report.update(object_id=name, support_id=support_id,
                              phase='initial', horizontal_correction_xy_m=horizontal_shift)
        if report['passed']:
            gap = report['actual_bottom_m'] - report['surface_z_m']
            if repair:
                shift = 0. if preserve_seated and abs(gap) <= GEOMETRIC_TOLERANCE_M else .003 - gap
                report['required_shift_z_m'] = shift
                moved_parts = parts_for({name, *above})
                report['passed'] = abs(shift) <= .20 and permitted(moved_parts, (0., 0., shift))
                if not report['passed']:
                    report['failure_reason'] = ('initialization_translation_budget_exceeded'
                        if max_translation_m is not None and not permitted(moved_parts, (0., 0., shift))
                        else 'vertical_repair_out_of_bounds')
                if report['passed']:
                    before = dict(report)
                    # Preserve a declared stack while moving its lower support.
                    # Otherwise the next child probe observes the old child pose
                    # over the repaired parent and can manufacture a large gap.
                    moved_parts = parts_for({name, *above})
                    for part in moved_parts:
                        position, orientation = part.get_position_orientation()
                        position = position.clone()
                        position[2] += shift
                        part.set_position_orientation(position, orientation)
                        part.keep_still()
                    record_translation(moved_parts)
                    report['correction_z_m'] = shift
                    report['translated_descendants'] = sorted(above)
                    if sync_query is not None:
                        sync_query()
                    after = measure()
                    after_gap = (after['actual_bottom_m'] - after['surface_z_m']
                                 if after['surface_z_m'] is not None else None)
                    # A zero-time PhysX synchronization can resolve a small
                    # contact penetration. Requiring the authored 3 mm air gap
                    # to survive that synchronization rejects an already seated
                    # object. This is only an initialization gate: native contact,
                    # speed and the continuous stable window are checked later.
                    if after['passed'] and (after_gap is None or not math.isfinite(after_gap)
                            or not -GEOMETRIC_TOLERANCE_M <= after_gap <= .004):
                        after.update(passed=False, failure_reason='repair_query_mismatch')
                    after['settled_validation_required'] = True
                    report.update(after, before_repair=before, gap_m=after_gap)
                    report['horizontal_correction_xy_m'] = horizontal_shift
            elif initial_check:
                from .physical_evidence import native_contact_evidence
                contact = native_contact_evidence(source, support_parts, parts)
                report['gap_m'] = gap
                report['contact_evidence'] = contact
                # This is only a pre-step placement gate at the user's 1 cm
                # tolerance, not proof of stable contact. Sleeping bodies may
                # have no contact reports yet. The normal settling monitor still
                # requires native contact or its stricter geometric tolerance.
                # A bowl wall / tray rim can hold a body above the surfaces
                # sampled by vertical rays. Use the same bounded native-contact
                # geometry as the settled check; contact alone is not stability.
                native_supported = contact['touching'] and -.01 <= gap <= .04
                report['passed'] = math.isfinite(gap) and (abs(gap) <= .01 or native_supported)
                report['acceptance_basis'] = ('native_contact' if native_supported else
                                              'initial_geometry' if report['passed'] else None)
                report['initial_placement_tolerance_m'] = .01
                report['settled_validation_required'] = True
                if not report['passed']:
                    report['failure_reason'] = 'initial_support_gap_requires_offline_repair'
            else:
                from .physical_evidence import native_contact_evidence
                contact = native_contact_evidence(source, support_parts, parts)
                report['contact_evidence'] = contact
                report['touching_support'] = contact['touching']
                report['speed_m_s'] = math.sqrt(sum(float(v)**2 for v in source.get_linear_velocity()))
                angular = (math.sqrt(sum(float(v)**2 for v in source.get_angular_velocity()))
                           if hasattr(source, 'get_angular_velocity') else None)
                report.update(gap_m=gap, angular_speed_rad_s=angular)
                moving = (not math.isfinite(report['speed_m_s']) or report['speed_m_s'] > .05
                          or angular is not None and (not math.isfinite(angular) or angular > .2))
                report['passed'] = (-.01 <= gap <= .04 and report['touching_support'] and not moving)
                if not report['passed']:
                    report['failure_reason'] = ('support_gap' if not -.01 <= gap <= .04 else
                        'missing_native_contact' if not contact['touching'] else 'moving_after_settle')
        if not repair and not initial_check:
            apply_support_tolerance(report, allow_geometric_tolerance)
        checks.append(report)
        visiting.remove(name)
        visited.add(name)
    for name in bindings:
        visit(name)
    return {'method': 'declared_support_collision_rays_and_settled_contact',
            'passed': all(c['passed'] for c in checks), 'checks': checks,
            'position_repair_enabled': repair,
            'max_vertical_correction_m': (min(.20, max_translation_m) if max_translation_m is not None else .20) if repair else 0.,
            'max_translation_m': max_translation_m,
            'accepted_translation_by_part_m': translation_used,
            'translation_measure': 'net_euclidean_displacement_from_pre_repair_pose',
            'horizontal_correction_m': 0,
            'geometric_tolerance_m': GEOMETRIC_TOLERANCE_M, 'full_mesh_contact_verified': False}
