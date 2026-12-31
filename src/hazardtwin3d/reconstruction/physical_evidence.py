"""Cheap conservative evidence, deliberately distinct from full contact/IK proof."""
import copy
import math
import re


def apply_contact_solver_iterations(env, resolved):
    """Apply explicit per-object solver precision without changing dynamics."""
    records = []
    for name, settings in resolved.get('contact_solver_iterations', {}).items():
        if set(settings) != {'position', 'velocity'}:
            raise ValueError('Contact solver settings require position and velocity counts')
        position, velocity = settings['position'], settings['velocity']
        if (type(position) is not int or not 1 <= position <= 128 or
                type(velocity) is not int or not 1 <= velocity <= 32):
            raise ValueError('Contact solver iterations must be within 1..128 / 1..32')
        obj = env.scene.object_registry('name', name)
        if obj is None:
            raise ValueError('Contact solver object is missing: ' + name)
        # EntityPrim routes these to the articulation root when present and
        # otherwise to every rigid link. Per-link attributes alone are ignored
        # for articulated appliances such as a toaster with a moving lever.
        obj.solver_position_iteration_count = position
        obj.solver_velocity_iteration_count = velocity
        records.append(dict(object_id=name, position=position, velocity=velocity))
    return records


def apply_baked_root_poses(resolved):
    """Spawn baked DatasetObjects at native roots before Environment can step.

    Stored scene configs retain bbox-center semantics. Only the in-memory OG
    config is converted; the later bbox placement pass must not convert twice.
    """
    poses = resolved.get('initialization_root_poses', {})
    converted = []
    for config in resolved['omnigibson_config']['objects']:
        if config.get('type') != 'DatasetObject' or config['name'] not in poses:
            continue
        pose = poses[config['name']]
        position, orientation = pose['position'], pose['orientation']
        if (len(position) != 3 or len(orientation) != 4 or
                not all(math.isfinite(v) for v in position + orientation) or
                abs(sum(v*v for v in orientation)-1.) > 1e-4):
            raise ValueError('Invalid baked root pose: ' + config['name'])
        config['position'] = list(position)
        config['orientation'] = list(orientation)
        converted.append(config['name'])
    resolved['_baked_root_poses_applied'] = converted
    return converted


def align_dataset_centers(env,resolved):
    """Scene specs use bbox centers; native DatasetObject poses use base frames."""
    import torch
    adjustments=[]
    for config in resolved['omnigibson_config']['objects']:
        if config.get('type')!='DatasetObject':continue
        if config['name'] in resolved.get('_baked_root_poses_applied', []):continue
        obj=env.scene.object_registry('name',config['name'])
        if obj is None:raise RuntimeError('Dataset object missing: '+config['name'])
        before=obj.get_position_orientation()[0].cpu().tolist()
        obj.set_bbox_center_position_orientation(
            position=torch.tensor(config['position'],dtype=torch.float32),
            orientation=torch.tensor(config['orientation'],dtype=torch.float32))
        after=obj.get_position_orientation()[0].cpu().tolist()
        if math.dist(before,after)>1e-6:
            adjustments.append(dict(object_id=config['name'],root_before_m=before,root_after_m=after,
                                    requested_bbox_center_m=config['position']))
    return adjustments


def flush_dataset_alignment(sim, resolved, adjustments, synchronize=None):
    """Flush relocated fixed articulations before placing dynamic task props.

    A zero-time update alone can leave a fixed appliance's collision shapes at
    its old root pose. One real physics step propagates that transform. Restore
    the complete authored state afterwards so impulses from initially embedded
    cookware, robot motion and joint changes cannot leak into initialization.
    This step is not evidence of settled support; normal settling follows.
    """
    if synchronize is None:
        from .scene_query_sync import synchronize_scene_queries
        synchronize = lambda: synchronize_scene_queries(sim)
    moved = {item['object_id'] for item in adjustments}
    fixed = [obj['name'] for obj in resolved['omnigibson_config']['objects']
             if obj.get('type') == 'DatasetObject' and obj.get('fixed_base')
             and obj['name'] in moved]
    synchronize()
    if not fixed:
        return {'physics_steps': 0, 'fixed_objects': [], 'state_restored': False}
    state = copy.deepcopy(sim.dump_state(serialized=False))
    try:
        sim.step_physics()
    finally:
        sim.load_state(state, serialized=False)
        synchronize()
    return {'physics_steps': 1, 'fixed_objects': fixed, 'state_restored': True}


def relation_evidence(relations, bounds, tolerance=0.06):
    checks = []
    for relation in relations:
        child_id, parent_id = relation['subject'], relation['object']
        if child_id not in bounds or parent_id not in bounds:
            continue
        child, parent = bounds[child_id], bounds[parent_id]
        predicate = relation['predicate']
        if predicate == 'supported_by':
            overlap = [min(child[1][i], parent[1][i]) - max(child[0][i], parent[0][i]) for i in range(2)]
            gap = child[0][2] - parent[1][2]
            checks.append({'subject': child_id, 'object': parent_id, 'predicate': predicate,
                'xy_overlap_m': overlap, 'vertical_gap_m': gap,
                'plausible': min(overlap) > 0 and abs(gap) <= tolerance})
        elif predicate == 'contained_in':
            center = [(child[0][i] + child[1][i])/2 for i in range(3)]
            checks.append({'subject': child_id, 'object': parent_id, 'predicate': predicate,
                'center_m': center, 'plausible': all(parent[0][i]-tolerance <= center[i] <= parent[1][i]+tolerance for i in range(3))})
    return {'method': 'post_settle_world_aabb', 'full_mesh_contact_verified': False, 'checks': checks}


def content_offsets(resolved):
    objects = {obj['id']: obj for obj in resolved['objects']}
    result = []
    for relation in resolved.get('relations', []):
        if relation['predicate'] != 'contained_in':
            continue
        child, parent = objects[relation['subject']], objects[relation['object']]
        if not child.get('visual_only'):
            continue
        q = parent['orientation_xyzw']
        yaw = 2*math.atan2(q[2], q[3])
        dx, dy, dz = [child['position_m'][i]-parent['position_m'][i] for i in range(3)]
        # A hollow primitive container may render its root at the basin bottom.
        dz -= parent.get('render_offset_z_m', 0)
        result.append((child['id'], parent['id'], [dx*math.cos(yaw)+dy*math.sin(yaw), -dx*math.sin(yaw)+dy*math.cos(yaw), dz]))
    return result


class RuntimeCompatibilityError(RuntimeError):
    code = 'missing_kinematics_states'


def prepare_physical_states(resolved):
    """Native relative states require kinematic states on BOTH operands."""
    logical = {name for obj in resolved['objects']
               for name in [obj['id'], *obj.get('engine_objects', [])]}
    changed = []
    for config in resolved['omnigibson_config']['objects']:
        if ('hand_risk' in resolved or 'human_risk' in resolved) and config.get('type')=='DatasetObject':
            # These tasks use native meshes as props/supports, not particle
            # emitters or cleaners. Keep default contact/kinematic states while
            # excluding unrelated semantic abilities (e.g. scaled spice shakers).
            abilities = {}
            if config.get('category') in {'washer', 'clothes_dryer'}:
                # These rules select by CATEGORY, even when semantic abilities
                # are disabled. Keep their state contract, not particle emitters.
                authored = config.get('abilities') or {}
                abilities = {name: copy.deepcopy(authored.get(name, {}))
                             for name in ('toggleable', 'openable', 'fillable')}
            if config.get('abilities') != abilities:
                config['abilities'] = abilities
                changed.append(config['name'])
        if config.get('type') == 'PrimitiveObject' and config['name'] in logical:
            if not config.get('include_default_states', True):
                config['include_default_states'] = True
                changed.append(config['name'])
    return changed


def native_contact_evidence(source, targets, source_parts=None):
    """Read actual PhysX contact pairs, including one-sided static-body reports.

    A geometric overlap is never a substitute for a reported contact. Unlike
    Touching's symmetric state query, this also works when a fixed support's
    sensor reports no contacts and avoids relative-state cache dependencies.
    """
    sources = [source, *(source_parts or ())]
    source_paths = {path for obj in sources for path in obj.link_prim_paths}
    target_paths = {path for target in targets for path in target.link_prim_paths}
    pairs = set()
    seen = set()
    for obj in (*sources, *targets):
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        for contact in obj.contact_list():
            a, b = str(contact.body0), str(contact.body1)
            if a in source_paths and b in target_paths:
                pairs.add((a, b))
            elif b in source_paths and a in target_paths:
                pairs.add((b, a))
    return {'touching': bool(pairs), 'method': 'native_contact_pairs',
            'pairs': [list(pair) for pair in sorted(pairs)]}


def native_support(check, child, parent, on_top, joint, pose, require_relative_states=True,
                   source_parts=None, target_parts=None):
    if child is not None and parent is not None and source_parts is not None:
        check['contact_evidence'] = native_contact_evidence(child, target_parts or [parent], source_parts)
    if child is None or parent is None or on_top not in child.states:
        check['native_on_top_status'] = 'unavailable'
        return
    missing = {obj.name: [state.__name__ for state in (joint, pose) if state not in obj.states]
               for obj in (child, parent)}
    missing = {name: states for name, states in missing.items() if states}
    if missing:
        if not require_relative_states:
            check.update(native_on_top_status='unavailable', missing_relative_states=missing)
            return
        raise RuntimeCompatibilityError(f"Support {check['subject']} -> {check['object']}: missing states {missing}")
    try:
        check['native_on_top'] = bool(child.states[on_top].get_value(parent))
    except KeyError as error:
        if not require_relative_states:
            check.update(native_on_top_status='unavailable', relative_state_error=str(error))
            return
        raise RuntimeCompatibilityError(f"Support {check['subject']} -> {check['object']}: native state dependency {error}") from error
    check['native_on_top_status'] = 'verified'
    check['evidence_method'] = 'native touching and vertical adjacency'


def rendered_logical_bounds(logical, bounds_by_name):
    """Use actual shell parts for containers whose root is a thin bottom plate."""
    root = bounds_by_name[logical['id']]
    if 'render_scale_m' not in logical and not logical.get('hidden_root'):
        return root
    bounds = [bounds_by_name[name] for name in logical.get('engine_objects', [])
              if name in bounds_by_name and (not logical.get('hidden_root') or name != logical['id'])]
    if not logical.get('hidden_root') or not bounds:
        bounds.append(root)
    return [[min(bound[0][i] for bound in bounds) for i in range(3)],
            [max(bound[1][i] for bound in bounds) for i in range(3)]]


def hide_visual_roots(env, resolved):
    """Hide alpha-zero grouping roots explicitly; their detail objects stay visible."""
    hidden = []
    for logical in resolved['objects']:
        if not logical.get('hidden_root'):
            continue
        obj = env.scene.object_registry('name', logical['id'])
        if obj is None:
            raise RuntimeError(f"Hidden grouping root {logical['id']} was not loaded")
        obj.visible = False
        if obj.visible:
            raise RuntimeError(f"Grouping root {logical['id']} remained visible")
        hidden.append(logical['id'])
    return hidden


def hide_disabled_particle_helpers(env, resolved, usd_geom=None):
    """Hide authored projection volumes when any profile disables native abilities.

    ParticleApplier normally hides its own projection volume during state
    initialization. Props loaded with abilities={} never initialize that state,
    leaving the asset's helper cone visible. Only that reserved visual path is
    eligible; real object geometry, collisions and enabled particle states stay
    under their existing owners.
    """
    hidden = []
    for config in resolved['omnigibson_config']['objects']:
        if config.get('type') != 'DatasetObject' or config.get('abilities') != {}:
            continue
        obj = env.scene.object_registry('name', config['name'])
        if obj is None:
            raise RuntimeError('Dataset object missing: ' + config['name'])
        if any(base.__name__ == 'ParticleModifier'
               for state_type in obj.states
               for base in getattr(state_type, '__mro__', ())):
            continue
        for link in obj.prim.GetChildren():
            if not re.fullmatch(r'meta__.+_particleapplier_\d+_\d+_link', link.GetName()):
                continue
            visuals = link.GetChild('visuals')
            mesh = visuals.GetChild('mesh_0') if visuals else None
            if not mesh or mesh.GetTypeName() not in {'Cone', 'Cylinder', 'Sphere', 'Cube'}:
                continue
            if usd_geom is None:
                from pxr import UsdGeom
                usd_geom = UsdGeom
            imageable = usd_geom.Imageable(mesh)
            before = imageable.ComputeVisibility()
            if before == 'invisible':
                continue
            imageable.MakeInvisible()
            if imageable.ComputeVisibility() != 'invisible':
                raise RuntimeError('Native particle helper remained visible: ' + str(mesh.GetPath()))
            hidden.append({'object_id': config['name'], 'prim_path': str(mesh.GetPath()),
                           'prim_type': mesh.GetTypeName(), 'visibility_before': str(before),
                           'visibility_after': 'invisible',
                           'reason': 'native_particle_abilities_disabled'})
    return hidden
