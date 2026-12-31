"""Relative scene poses, bounded support repairs and declarative local edits."""
import copy
import math

PREDICATES = {'supported_by', 'attached_to', 'contained_in'}


def vector(value, length=3):
    if not isinstance(value, list) or len(value) != length or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(f'Expected {length} finite numbers')
    return value


def relation_assumptions(spec):
    declared = set()
    if not isinstance(spec.get('relation_assumptions', []), list):
        raise ValueError('relation_assumptions must be a list')
    for item in spec.get('relation_assumptions', []):
        if not isinstance(item, dict) or set(item) != {'subject', 'predicate', 'object', 'reason'}:
            raise ValueError('relation_assumptions require subject, predicate, object and reason')
        if item['predicate'] not in PREDICATES or not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Inferred relation needs a supported predicate and explicit reason')
        declared.add((item['subject'], item['predicate'], item['object']))
    return declared


def prepare_graph(spec, catalog, max_shift=0.12):
    """Resolve poses and place supported objects from geometry, not model guesses.

    The model still declares *which* object supports another object.  It does
    not get to decide the final contact coordinates: for task props and other
    non-structural objects the compiler projects the object to the nearest
    legal point on the parent's footprint.  Structural/reference objects keep
    the older bounded-repair behaviour so a bad relation remains visible as a
    validation error instead of silently changing the reconstruction.
    """
    objects = {o['id']: o for o in spec['objects']}
    if any(o.get('asset_ref') not in catalog for o in objects.values()):
        raise ValueError('Object references an unknown asset')
    relations = spec.setdefault('relations', [])
    for subject, predicate, parent in relation_assumptions(spec):
        relation = {'subject': subject, 'predicate': predicate, 'object': parent}
        if subject not in objects or parent not in objects or subject == parent:
            raise ValueError('Inferred relation references missing or identical objects')
        if relation not in relations:
            relations.append(relation)
    parents, priorities = {}, {}
    rank = {'attached_to': 0, 'supported_by': 1, 'contained_in': 2}
    structural_categories = {
        'floor', 'wall', 'cabinet', 'lower_cabinet', 'upper_cabinet',
        'counter', 'countertop', 'stove', 'range_hood', 'refrigerator',
    }

    def may_anchor(child, child_asset):
        category = child_asset.get('category')
        # Scenario additions, loose falling props, and ordinary task props are
        # deliberately placed by the framework.  Large scene structure is not.
        if child.get('source_kind') == 'scenario':
            return True
        if isinstance(child.get('falling_role'), dict):
            return child['falling_role'].get('mobility') == 'loose'
        return category not in structural_categories

    def move_descendants(name, delta):
        for child_id, parent_id in parents.items():
            if parent_id == name:
                objects[child_id]['position_m'] = [
                    objects[child_id]['position_m'][i] + delta[i] for i in range(3)]
                move_descendants(child_id, delta)

    for r in relations:
        if r['predicate'] in PREDICATES:
            local_parent = (objects.get(r['subject'], {}).get('relative_pose') or {}).get('parent')
            priority = 3 if local_parent == r['object'] else rank[r['predicate']]
            if priority > priorities.get(r['subject'], -1):
                parents[r['subject']] = r['object']
                priorities[r['subject']] = priority
    adjacency = {}
    for relation in relations:
        if relation['predicate'] in PREDICATES:
            adjacency.setdefault(relation['subject'], []).append(relation['object'])
    checked, active = set(), set()
    def check_cycle(name):
        if name in active:
            raise ValueError('Physical relation graph contains a cycle')
        if name in checked:
            return
        active.add(name)
        for parent in adjacency.get(name, []):
            if parent not in objects:
                raise ValueError(f'Missing parent for {name}')
            check_cycle(parent)
        active.remove(name)
        checked.add(name)
    for name in objects:
        check_cycle(name)
    done, visiting, repairs = set(), set(), []

    def visit(name):
        if name in visiting:
            raise ValueError('Relative placement / physical relation cycle')
        if name in done:
            return
        visiting.add(name)
        obj = objects[name]
        if name in parents:
            if parents[name] not in objects:
                raise ValueError(f'Missing parent for {name}')
            visit(parents[name])
        local = obj.get('relative_pose')
        if local is not None:
            if not isinstance(local, dict) or set(local) - {'parent', 'position_m', 'yaw_deg'}:
                raise ValueError('relative_pose allows parent, position_m and yaw_deg')
            parent_id = local.get('parent')
            if parents.get(name) != parent_id:
                raise ValueError('relative_pose.parent must agree with a physical relation')
            parent = objects[parent_id]
            offset = vector(local.get('position_m'))
            angle = math.radians(parent.get('yaw_deg', 0))
            x, y, z = offset
            obj['position_m'] = [parent['position_m'][0] + x*math.cos(angle) - y*math.sin(angle),
                                 parent['position_m'][1] + x*math.sin(angle) + y*math.cos(angle),
                                 parent['position_m'][2] + z]
            yaw = local.get('yaw_deg', 0)
            if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
                raise ValueError('relative_pose.yaw_deg must be finite')
            obj['yaw_deg'] = parent.get('yaw_deg', 0) + yaw
        visiting.remove(name)
        done.add(name)

    for name in objects:
        visit(name)
    for r in relations:
        if r['predicate'] != 'supported_by':
            continue
        child, parent = objects[r['subject']], objects[r['object']]
        child_asset, parent_asset = catalog[child['asset_ref']], catalog[parent['asset_ref']]
        if child_asset.get('object_type') == 'Robot':
            continue
        if parent_asset['category'] in ('floor', 'wall'):
            # A complete human body is authored as a bbox centre, so its
            # standing pose has one deterministic legal Z: feet on the floor.
            # Preserve the model's XY and yaw; only repair an invalid height.
            if parent_asset['category'] == 'floor' and child_asset.get('human_asset'):
                expected_z = (parent['position_m'][2] + parent.get('size_m', parent_asset['default_size_m'])[2] / 2
                              + child.get('size_m', child_asset['default_size_m'])[2] / 2)
                delta_z = expected_z - child['position_m'][2]
                if abs(delta_z) > 1e-6:
                    child['position_m'][2] = expected_z
                    move_descendants(child['id'], [0.0, 0.0, delta_z])
                    repairs.append({'type': 'floor_foot_anchor', 'object_id': child['id'],
                                    'parent': parent['id'], 'translation_z_m': delta_z,
                                    'method': 'deterministic_floor_foot_contact'})
            continue
        size = child.get('size_m', child_asset['default_size_m'])
        support_size = parent.get('size_m', parent_asset['default_size_m'])
        contact_offset = [0, 0]
        contact_size = size[:2]
        if child_asset.get('smooth_faucet'):
            # The mounting base bears weight; its arch intentionally overhangs
            # the basin. Moving the whole arch onto the slab misplaces the outlet.
            from .faucet_geometry import gooseneck_mesh
            contact_offset = [0, gooseneck_mesh(size)['base_y']]
            contact_size = [size[0]*.84, size[0]*.84]
        angle = math.radians(parent.get('yaw_deg', 0))
        delta = [child['position_m'][i] - parent['position_m'][i] for i in range(2)]
        child_angle = math.radians(child.get('yaw_deg', 0))
        delta[0] += contact_offset[0]*math.cos(child_angle)-contact_offset[1]*math.sin(child_angle)
        delta[1] += contact_offset[0]*math.sin(child_angle)+contact_offset[1]*math.cos(child_angle)
        local = [delta[0]*math.cos(angle) + delta[1]*math.sin(angle),
                 -delta[0]*math.sin(angle) + delta[1]*math.cos(angle)]
        relative_yaw = math.radians(child.get('yaw_deg', 0) - parent.get('yaw_deg', 0))
        radii = [(abs(math.cos(relative_yaw))*contact_size[i] + abs(math.sin(relative_yaw))*contact_size[1-i])/2 for i in range(2)]
        corrected = list(local)
        for i in range(2):
            available = support_size[i]/2 - radii[i]
            if available < 0:
                # There is no physically valid placement if the contact patch
                # is wider than its support.  Keep this as a hard error.
                raise ValueError(
                    f"{child['id']} contact footprint is larger than {parent['id']}"
                )
            corrected[i] = max(-available, min(available, local[i]))
        shift = math.dist(local, corrected)
        outside = any(abs(local[i]) >= support_size[i]/2 + radii[i] for i in range(2))
        if outside and not may_anchor(child, child_asset):
            raise ValueError(f"{child['id']} has no support footprint overlap with {parent['id']}; reposition the child or its support")
        # Small corrections preserve authored/reference geometry.  A task prop
        # outside its declared support is instead projected to the nearest
        # legal point; this is deterministic and bounded by the support itself.
        if 1e-6 < shift and (shift <= max_shift or outside):
            old_position = list(child['position_m'])
            child['position_m'][0] += (corrected[0]-local[0])*math.cos(angle)-(corrected[1]-local[1])*math.sin(angle)
            child['position_m'][1] += (corrected[0]-local[0])*math.sin(angle)+(corrected[1]-local[1])*math.cos(angle)
            delta = [child['position_m'][i] - old_position[i] for i in range(3)]
            move_descendants(child['id'], delta)
            repairs.append({'type': 'support_anchor' if outside else 'support_footprint',
                            'object_id': child['id'], 'parent': parent['id'],
                            'shift_m': shift,
                            'method': 'nearest_legal_contact_point'})
    return repairs


def synchronize_spec(spec, resolved):
    """One final pose authority, with relative coordinates refreshed after repairs."""
    before = copy.deepcopy({'objects': spec['objects'], 'robot': spec.get('robot'), 'camera': spec['camera']})
    objects = {o['id']: o for o in spec['objects']}
    for actual in resolved['objects']:
        obj = objects[actual['id']]
        obj['position_m'] = list(actual['position_m'])
        if actual.get('human_asset'):
            obj['size_m'] = list(actual['size_m'])
        q = actual['orientation_xyzw']
        obj['yaw_deg'] = math.degrees(2*math.atan2(q[2], q[3]))
    if resolved.get('robot'):
        spec['robot'] = copy.deepcopy(resolved['robot'])
    spec['camera'] = copy.deepcopy(resolved['camera'])
    for obj in objects.values():
        if obj.get('relative_pose') is None:
            continue
        parent = objects[obj['relative_pose']['parent']]
        angle = math.radians(parent.get('yaw_deg', 0))
        dx, dy, dz = [obj['position_m'][i] - parent['position_m'][i] for i in range(3)]
        obj['relative_pose'] = {'parent': parent['id'],
            'position_m': [dx*math.cos(angle) + dy*math.sin(angle), -dx*math.sin(angle) + dy*math.cos(angle), dz],
            'yaw_deg': obj['yaw_deg'] - parent.get('yaw_deg', 0)}
    resolved['configuration_provenance'] = {'source': before, 'effective': 'scene_spec.json',
        'reason': 'Supports, relative poses, bounded geometry repairs, robot aiming and camera clearance resolved by framework'}


def _merge_patch_fields(original, changes):
    """Merge partial records without discarding omitted sibling fields."""
    result = copy.deepcopy(original)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_patch_fields(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def apply_patch(previous, patch):
    if not isinstance(previous, dict) or not isinstance(patch, dict):
        raise ValueError('A local patch requires an existing full candidate')
    allowed = {'objects', 'camera', 'lighting', 'robot', 'relations_add', 'relations_remove',
               'relation_assumptions', 'observation', 'custom_assets_add', 'custom_assets', 'custom_assets_remove', 'framing_priority',
               'assumptions', 'unresolved', 'objects_add', 'objects_remove', 'layout_preferences'}
    if set(patch) - allowed:
        raise ValueError('Unsupported patch fields: ' + str(sorted(set(patch) - allowed)))
    result = copy.deepcopy(previous)
    spec = result['scene_spec']
    objects = {o['id']: o for o in spec['objects']}
    patch = copy.deepcopy(patch)
    additions = patch.get('objects_add', [])
    if not isinstance(additions, list):
        raise ValueError('objects_add must be a list of complete scenario object definitions')
    # Compatibility: some models put a complete new scenario object in the
    # keyed update map. Materialize it before resolving existing relations.
    changes_map = patch.get('objects', {})
    if isinstance(changes_map, dict):
        for name, changes in list(changes_map.items()):
            if name not in objects and isinstance(changes, dict) and changes.get('id') == name:
                additions.append(changes)
                del changes_map[name]
    for obj in additions:
        if (not isinstance(obj, dict) or not isinstance(obj.get('id'), str)
                or not obj['id'].startswith('scenario_') or obj.get('source_kind') != 'scenario'
                or obj.get('source_observation_id') != obj['id']
                or not {'asset_ref', 'position_m', 'size_m'} <= obj.keys()):
            raise ValueError('objects_add requires complete scenario_ objects with matching source_observation_id and source_kind=scenario')
        if obj['id'] in objects:
            raise ValueError(f"objects_add must not overwrite {obj['id']}; patch the existing object instead")
        spec['objects'].append(copy.deepcopy(obj))
        objects[obj['id']] = spec['objects'][-1]
    removals = patch.get('objects_remove', [])
    if not isinstance(removals, list) or any(not isinstance(name, str) for name in removals):
        raise ValueError('objects_remove must be a list of object IDs')
    for name in removals:
        if name not in objects:
            raise ValueError(f'objects_remove references unknown object {name}')
        if objects[name].get('source_kind') != 'scenario' or not name.startswith('scenario_'):
            raise ValueError(f'objects_remove may remove only scenario objects: {name}')
    if removals:
        removed = set(removals)
        spec['objects'][:] = [obj for obj in spec['objects'] if obj['id'] not in removed]
        for relation_key in ('relations', 'relation_assumptions'):
            spec[relation_key] = [r for r in spec.get(relation_key, [])
                                   if r.get('subject') not in removed and r.get('object') not in removed]
        objects = {o['id']: o for o in spec['objects']}
    # Apply removals before deriving relative poses. A repair may be replacing a
    # stale support relation whose old parent no longer exists in the candidate.
    relations_remove = patch.get('relations_remove', [])
    if not isinstance(relations_remove, list):
        raise ValueError('relations_remove must be a list')
    for relation in relations_remove:
        if relation in spec.get('relations', []):
            spec['relations'].remove(relation)
            subject = relation.get('subject') if isinstance(relation, dict) else None
            if subject in objects:
                objects[subject].pop('relative_pose', None)
    for relation in spec.get('relations', []):
        if relation['predicate'] not in PREDICATES:
            continue
        subject, parent_id = relation['subject'], relation['object']
        if subject not in objects or parent_id not in objects:
            raise ValueError(
                f"Existing relation {subject} {relation['predicate']} {parent_id} references a missing object; "
                "remove or repair that relation in the patch"
            )
        child, parent = objects[subject], objects[parent_id]
        if child.get('relative_pose') is not None:
            continue
        angle = math.radians(parent.get('yaw_deg', 0))
        dx, dy, dz = [child['position_m'][i] - parent['position_m'][i] for i in range(3)]
        child['relative_pose'] = {'parent': parent['id'],
            'position_m': [dx*math.cos(angle) + dy*math.sin(angle), -dx*math.sin(angle) + dy*math.cos(angle), dz],
            'yaw_deg': child.get('yaw_deg', 0) - parent.get('yaw_deg', 0)}
    mutable = {'position_m', 'size_m', 'yaw_deg', 'appearance', 'relative_pose', 'asset_ref'}
    if spec.get('scene_profile') == 'falling_risk':
        mutable.add('falling_role')
    object_changes = patch.get('objects', {})
    if isinstance(object_changes, list):
        # Accept the common model form [{"id": "...", "position_m": [...]}]
        # while keeping the canonical patch representation keyed by object id.
        normalized = {}
        for item in object_changes:
            if not isinstance(item, dict) or not isinstance(item.get('id'), str):
                raise ValueError('Object patch lists require an id on every entry')
            name = item['id']
            changes = {key: value for key, value in item.items() if key != 'id'}
            if name in normalized:
                raise ValueError(f'Duplicate object patch for {name}')
            normalized[name] = changes
        object_changes = normalized
    if not isinstance(object_changes, dict):
        raise ValueError('patch.objects must be an object keyed by object id or a list of objects with id fields')
    for name, changes in object_changes.items():
        if name not in objects or not isinstance(changes, dict) or set(changes) - mutable:
            raise ValueError(f'Invalid object patch for {name}; identity and provenance are immutable')
        for field, value in changes.items():
            if field in ('appearance', 'relative_pose') and isinstance(value, dict):
                current = objects[name].get(field)
                if current is not None and not isinstance(current, dict):
                    raise ValueError(f'{name}.{field} must be an object or null')
                objects[name][field] = _merge_patch_fields(current or {}, value)
            else:
                objects[name][field] = copy.deepcopy(value)
        if ('position_m' in changes or 'yaw_deg' in changes) and 'relative_pose' not in changes:
            objects[name].pop('relative_pose', None)
    for name in ('camera', 'lighting', 'robot'):
        if name in patch:
            if not isinstance(patch[name], dict):
                raise ValueError(f'{name} patch must be an object')
            current = spec.get(name)
            if current is not None and not isinstance(current, dict):
                raise ValueError(f'{name} must be an object or null')
            spec[name] = _merge_patch_fields(current or {}, patch[name])
    robot_source = (spec.get('robot') or {}).get('source_observation_id')
    if robot_source in objects and 'position_m' in patch.get('robot', {}):
        objects[robot_source]['position_m'] = list(patch['robot']['position_m'])
        objects[robot_source].pop('relative_pose', None)
    from .robot_support import move_pedestal_with_robot
    move_pedestal_with_robot(previous['scene_spec'], spec, patch)
    for relation in patch.get('relations_add', []):
        if relation not in spec['relations']:
            spec['relations'].append(copy.deepcopy(relation))
    for name in ('relation_assumptions', 'framing_priority', 'layout_preferences'):
        if name in patch:
            spec[name] = copy.deepcopy(patch[name])
    for name in ('assumptions', 'unresolved'):
        if name in patch:
            if not isinstance(patch[name], list) or not all(isinstance(item, str) for item in patch[name]):
                raise ValueError(f'{name} patch must be a list of strings')
            spec[name] = copy.deepcopy(patch[name])
    # Models commonly use the full-scene name for local custom asset repairs.
    # Merge by ID; omitted assets survive and catalog/schema validation still runs.
    asset_changes = patch.get('custom_assets', [])
    if isinstance(asset_changes, dict):
        entries = []
        for identifier, changes in asset_changes.items():
            if (not isinstance(identifier, str) or not isinstance(changes, dict)
                    or changes.get('id', identifier) != identifier):
                raise ValueError('custom_assets map requires matching asset ids')
            entries.append({'id': identifier, **changes})
        asset_changes = entries
    if not isinstance(asset_changes, list):
        raise ValueError('custom_assets patch must be a list or an object keyed by asset id')
    assets = spec.setdefault('custom_assets', []) if asset_changes else spec.get('custom_assets', [])
    by_id = {asset['id']: index for index, asset in enumerate(assets)}
    seen = set()
    for changes in asset_changes:
        if not isinstance(changes, dict) or not isinstance(changes.get('id'), str):
            raise ValueError('custom_assets patch entries require an id')
        identifier = changes['id']
        if identifier in seen:
            raise ValueError(f'Duplicate custom asset patch for {identifier}')
        seen.add(identifier)
        if identifier in by_id:
            index = by_id[identifier]
            assets[index] = _merge_patch_fields(assets[index], changes)
        else:
            by_id[identifier] = len(assets)
            assets.append(copy.deepcopy(changes))
    existing = {a['id'] for a in spec.get('custom_assets', [])}
    for asset in patch.get('custom_assets_add', []):
        if asset['id'] in existing:
            raise ValueError('Asset patches must not overwrite existing definitions')
        spec.setdefault('custom_assets', []).append(copy.deepcopy(asset))
        existing.add(asset['id'])
    removals = patch.get('custom_assets_remove', [])
    if not isinstance(removals, list) or any(not isinstance(name, str) for name in removals):
        raise ValueError('custom_assets_remove must be a list of custom asset IDs')
    unknown = set(removals) - {a['id'] for a in spec.get('custom_assets', [])}
    if unknown:
        raise ValueError('custom_assets_remove references unknown custom assets: ' + str(sorted(unknown)))
    still_used = [o['id'] for o in spec['objects'] if o['asset_ref'] in removals]
    if still_used:
        raise ValueError('Replace object asset_ref before removing its custom asset: ' + str(still_used))
    if removals:
        spec['custom_assets'] = [a for a in spec['custom_assets'] if a['id'] not in removals]
    if 'observation' in patch:
        observation_patch = patch['observation']
        if not isinstance(observation_patch, dict):
            raise ValueError('observation patch must be an object')
        observation = result.get('observation', {})
        if not isinstance(observation, dict):
            raise ValueError('Existing candidate observation must be an object')
        merged = copy.deepcopy(observation)
        for key, value in observation_patch.items():
            if key != 'objects':
                if isinstance(value, dict) and isinstance(merged.get(key), dict):
                    merged[key] = _merge_patch_fields(merged[key], value)
                else:
                    merged[key] = copy.deepcopy(value)
                continue
            if isinstance(value, dict):
                entries = []
                for identifier, changes in value.items():
                    if not isinstance(identifier, str) or not isinstance(changes, dict) or changes.get('id', identifier) != identifier:
                        raise ValueError('observation.objects map must contain matching object ids and object fields')
                    entries.append({'id': identifier, **changes})
                value = entries
            if not isinstance(value, list):
                raise ValueError('observation.objects patch must be a list')
            existing = merged.get('objects', [])
            if not isinstance(existing, list):
                raise ValueError('Existing observation.objects must be a list')
            by_id = {obj.get('id'): obj for obj in existing if isinstance(obj, dict) and obj.get('id')}
            order = [obj.get('id') for obj in existing if isinstance(obj, dict) and obj.get('id')]
            for item in value:
                if not isinstance(item, dict) or not isinstance(item.get('id'), str):
                    raise ValueError('Observation object patches require an id on every entry')
                identifier = item['id']
                if identifier in by_id:
                    by_id[identifier] = _merge_patch_fields(by_id[identifier], item)
                else:
                    by_id[identifier] = copy.deepcopy(item)
                    order.append(identifier)
            merged['objects'] = [by_id[identifier] for identifier in order]
        result['observation'] = merged
    return result
