"""Pinned round-robin selection of installed, open cooking vessels."""
import copy
import fcntl
import json
import math
import os
from pathlib import Path

# Interleave shapes, rather than exhausting all stockpots before trying a pan.
COOKWARE_CYCLE = (('frying_pan', 'aewpzn'), ('wok', 'pobfpe'),
                  ('saucepan', 'fsinsu'), ('saucepot', 'chjetk'),
                  ('stockpot', 'azoiaq'),
                  ('frying_pan', 'cprjvq'), ('saucepot', 'fbfmwt'), ('stockpot', 'dcleem'),
                  ('frying_pan', 'hzspwg'), ('saucepot', 'kvgaar'), ('stockpot', 'fuzmdd'),
                  ('frying_pan', 'jpzusm'), ('saucepot', 'obuxbe'), ('stockpot', 'grrcna'),
                  ('frying_pan', 'mhndon'), ('saucepot', 'ozrwwk'), ('stockpot', 'gxiqbw'),
                  ('frying_pan', 'sfbdjn'), ('saucepot', 'pkfydm'), ('stockpot', 'lfnbhc'),
                  ('frying_pan', 'snvhlz'), ('saucepot', 'sthkfz'), ('stockpot', 'oshwps'),
                  ('frying_pan', 'vycozd'), ('saucepot', 'tfzijn'), ('saucepot', 'urqzec'),
                  ('saucepot', 'uvzmss'), ('saucepot', 'vqtkwq'), ('saucepot', 'wfryvm'))


def cookware_asset(index, objects_root=None, asset_id=None):
    from .asset_retrieval import default_objects_root
    root = Path(objects_root) if objects_root else default_objects_root()
    category, model = COOKWARE_CYCLE[index % len(COOKWARE_CYCLE)]
    if asset_id is not None:
        matches = [(c, m) for c, m in COOKWARE_CYCLE
                   if f'ordered_cookware_{c}_{m}' == asset_id]
        if not matches:
            raise ValueError(f'Pinned cookware is not configured: {asset_id}')
        category, model = matches[0]
    folder = root / category / model
    if not any((folder / 'usd' / (model + suffix)).is_file()
               for suffix in ('.usd', '.encrypted.usd')):
        raise FileNotFoundError(f'Configured cookware asset missing: {folder}')
    metadata = json.loads((folder / 'misc/metadata.json').read_text())
    native = metadata['bbox_size']
    factor = min(.27 / min(native[:2]), .56 / max(native[:2]))
    size = [v * factor for v in native]
    calibrations = json.loads((Path(__file__).parent / 'assets/cookware_geometry.json').read_text())['models']
    geometry = copy.deepcopy(calibrations[f'{category}/{model}'])
    geometry['oil_diameter_m'] = 2*geometry['oil_radius_native_m']*factor
    center = geometry['cavity_center_native_m']
    geometry['body_offset_xy'] = [(metadata['base_link_offset'][i] - center[i])*factor for i in range(2)]
    geometry['oil_root_offset_m'] = [v*factor for v in center]
    return dict(id=f'ordered_cookware_{category}_{model}', category='pot',
                compatible_categories=list(dict.fromkeys(['pot', category] + (['pan'] if category in {'frying_pan', 'wok', 'saucepan'} else []))), object_type='DatasetObject',
                dataset_category=category, dataset_model=model, default_size_m=size,
                rgba=[1, 1, 1, 1], roughness=.35, metallic=.5, fixed_base=(category == 'wok'),
                cookware_geometry=geometry,
                cookware_sequence_index=index)


def select_cookware(output_dir, profile, resume=True, state_dir=None):
    if profile != 'kitchen_oil_fire':
        return None
    from .io import write_json
    output = Path(output_dir)
    state = Path(state_dir or os.environ.get('COOKWARE_SELECTION_STATE_DIR',
        str(Path(__file__).resolve().parents[2] / 'outputs' / 'asset_selection')))
    state.mkdir(parents=True, exist_ok=True)
    pin = output / 'cookware_selection.json'
    with (state / 'cookware.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if resume and pin.is_file():
            selected = json.loads(pin.read_text())
            # A longer cycle must not silently reinterpret an existing scene's pin.
            asset = cookware_asset(selected['index'], asset_id=selected['asset_id'])
            return asset
        cursor = state / 'cookware_cursor.json'
        index = json.loads(cursor.read_text())['next_index'] if cursor.is_file() else 0
        asset = cookware_asset(index)
        output.mkdir(parents=True, exist_ok=True)
        write_json(pin, dict(index=index, asset_id=asset['id'], policy='ordered_open_cookware_wrap'))
        write_json(cursor, dict(next_index=index + 1))
        return asset


def attach_selection(catalog, asset):
    if asset is None:
        return catalog
    result = copy.deepcopy(catalog)
    result['assets'] = [a for a in result['assets'] if 'cookware_sequence_index' not in a]
    result['assets'].append(copy.deepcopy(asset))
    return result


def bind_cookware(spec, catalog):
    """Bind task oil containers to the pinned asset before normal validation."""
    if spec.get('scene_profile') != 'kitchen_oil_fire':
        return
    selected = next((a for a in catalog['assets'] if 'cookware_sequence_index' in a), None)
    if selected is None:
        return
    by_asset = {a['id']: a for a in catalog['assets']}
    objects = {o['id']: o for o in spec['objects']}
    relations = list(spec.get('relations', []))
    for relation in relations:
        if relation['predicate'] != 'supported_by':
            continue
        pot = objects.get(relation['subject'])
        support = objects.get(relation['object'])
        if not pot or not support:
            continue
        child_asset = by_asset.get(pot.get('asset_ref'), {})
        parent_asset = by_asset.get(support.get('asset_ref'), {})
        if parent_asset.get('category') != 'stove' or child_asset.get('category') not in {
                'pot', 'stockpot', 'saucepot', 'saucepan', 'frying_pan', 'wok', 'pan'}:
            continue
        if any(r['predicate']=='contained_in' and r['object']==pot['id']
               and by_asset.get(objects.get(r['subject'], {}).get('asset_ref'), {}).get('category')
               in {'oil', 'cooking_oil'} for r in relations):
            continue
        previous_size = pot.get('size_m', child_asset.get('default_size_m', selected['default_size_m']))
        factor = min(1., max(.16, min(previous_size[:2])) / min(selected['default_size_m'][:2]))
        if pot.get('asset_ref') != selected['id']:
            yaw = math.radians(pot.get('yaw_deg', 0))
            dx, dy = [v*factor for v in selected['cookware_geometry']['body_offset_xy']]
            pos = pot['position_m']
            pot['position_m'] = [pos[0]+dx*math.cos(yaw)-dy*math.sin(yaw),
                                 pos[1]+dx*math.sin(yaw)+dy*math.cos(yaw), pos[2]]
        pot.update(asset_ref=selected['id'], size_m=[v*factor for v in selected['default_size_m']],
                   appearance=dict(rgba=[1,1,1,1],preserve_native_diffuse=True,roughness=.35,metallic=.5))
    for relation in relations:
        child = objects.get(relation['subject'])
        if relation['predicate'] != 'contained_in' or not child:
            continue
        if by_asset.get(child.get('asset_ref'), {}).get('category') not in {'oil', 'cooking_oil'}:
            continue
        pot = objects.get(relation['object'])
        if pot:
            if pot.get('asset_ref') != selected['id'] and 'position_m' in pot:
                yaw = math.radians(pot.get('yaw_deg', 0))
                dx, dy = selected['cookware_geometry']['body_offset_xy']
                center = child.get('position_m', pot['position_m'])
                pot['position_m'] = [center[0] + dx*math.cos(yaw)-dy*math.sin(yaw),
                                     center[1] + dx*math.sin(yaw)+dy*math.cos(yaw),
                                     pot['position_m'][2]]
            pot['asset_ref'] = selected['id']
            pot['size_m'] = list(selected['default_size_m'])
            pot['appearance'] = dict(rgba=[1, 1, 1, 1], preserve_native_diffuse=True,
                                     roughness=.35, metallic=.5)


def apply_cookware(resolved, catalog, spec=None, asset=None):
    """Replace vessels in-place; retain burner position and native proportions."""
    by_id = {o['id']: o for o in resolved['objects']}
    assets = {a['id']: a for a in catalog['assets']}
    configs = {o['name']: o for o in resolved['omnigibson_config']['objects']}
    specs = {o['id']: o for o in (spec or {}).get('objects', [])}
    changes = []
    for effect in resolved.get('fire_effects', []):
        if not effect.get('pot_id'):
            continue
        pot = by_id[effect['pot_id']]
        oil = by_id.get(effect.get('oil_id'))
        selected = asset or assets.get(pot['asset_ref'], {})
        if 'cookware_geometry' not in selected:
            continue
        if any(c['pot_id'] == pot['id'] for c in changes):
            continue
        factor = (min(1., max(.16, min(pot['size_m'][:2])) / min(selected['default_size_m'][:2]))
                  if oil is None else 1.)
        size = [v*factor for v in selected['default_size_m']]
        bottom = pot['position_m'][2] - pot['size_m'][2] / 2
        # Oil marks the bowl center; bbox centers of handled pans do not.
        center = list((oil or pot)['position_m'][:2])
        q = pot['orientation_xyzw']
        yaw = 2 * math.atan2(q[2], q[3])
        dx, dy = [v*factor for v in selected['cookware_geometry']['body_offset_xy']]
        if oil is None and pot.get('cookware_geometry'):
            old_dx, old_dy = pot['cookware_geometry']['body_offset_xy']
            center = [pot['position_m'][0] - old_dx*math.cos(yaw)+old_dy*math.sin(yaw),
                      pot['position_m'][1] - old_dx*math.sin(yaw)-old_dy*math.cos(yaw)]
        elif oil is None and pot.get('asset_ref') == selected['id']:
            center = [pot['position_m'][0] - dx*math.cos(yaw)+dy*math.sin(yaw),
                      pot['position_m'][1] - dx*math.sin(yaw)-dy*math.cos(yaw)]
        pos = [center[0] + dx*math.cos(yaw)-dy*math.sin(yaw),
               center[1] + dx*math.sin(yaw)+dy*math.cos(yaw), bottom+size[2]/2]
        old_engines = set(pot.get('engine_objects', [pot['id']]))
        fixed = selected['fixed_base'] or oil is None
        resolved['omnigibson_config']['objects'] = [o for o in resolved['omnigibson_config']['objects']
            if o['name'] not in old_engines]
        pot.update(asset_ref=selected['id'], object_type='DatasetObject', primitive_type=None,
                   dataset_category=selected['dataset_category'], dataset_model=selected['dataset_model'],
                   position_m=pos, size_m=size, rgba=[1,1,1,1], fixed_base=fixed,
                   roughness=.35, metallic=.5, engine_objects=[pot['id']])
        for stale in ('external_asset', 'human_asset', 'hidden_root', 'render_scale_m', 'render_offset_z_m'):
            pot.pop(stale, None)
        pot['cookware_geometry'] = copy.deepcopy(selected['cookware_geometry'])
        pot['cookware_geometry']['body_offset_xy'] = [dx,dy]
        if 'oil_root_offset_m' in pot['cookware_geometry']:
            pot['cookware_geometry']['oil_root_offset_m'] = [v*factor for v in selected['cookware_geometry']['oil_root_offset_m']]
        resolved['omnigibson_config']['objects'].append(dict(type='DatasetObject', name=pot['id'],
            category=pot['dataset_category'], model=pot['dataset_model'], position=pos,
            orientation=q, bounding_box=size, fixed_base=fixed, visual_only=False,
            include_default_states=True))
        for name in old_engines:
            resolved.get('material_bindings', {}).pop(name, None)
        resolved.setdefault('material_bindings', {})[pot['id']] = dict(
            diffuse_rgba=[1,1,1,1], preserve_native_diffuse=True, roughness=.35, metallic=.5)
        contents = [oil] if oil is not None else []
        if oil is None:
            for relation in resolved.get('relations', []):
                if relation['predicate'] != 'contained_in' or relation['object'] != pot['id']:
                    continue
                fluid = by_id.get(relation['subject'], {})
                category = str(assets.get(fluid.get('asset_ref'), {}).get('category', '')).lower()
                if (fluid.get('visual_only') and fluid.get('primitive_type') == 'Cylinder'
                        and ('liquid' in category or category in {'water','milk','soup'})
                        and fluid['size_m'][2] < .15*min(fluid['size_m'][:2])):
                    contents.append(fluid)
        for fluid in contents:
            diameter = selected['cookware_geometry']['oil_diameter_m']*factor
            if oil is None:
                diameter = min(diameter, *fluid['size_m'][:2])
            fluid_size = [diameter, diameter, .006 if oil is not None else fluid['size_m'][2]]
            fluid_pos = [*center, bottom + size[2]*selected['cookware_geometry']['oil_height_ratio']]
            fluid.update(position_m=fluid_pos, size_m=fluid_size)
            configs[fluid['id']].update(position=fluid_pos, scale=fluid_size)
        for obj in [pot, *contents]:
            if obj['id'] in specs:
                specs[obj['id']].update(asset_ref=obj['asset_ref'], position_m=list(obj['position_m']),
                                        size_m=list(obj['size_m']))
                specs[obj['id']].pop('relative_pose', None)
        if pot['id'] in specs:
            specs[pot['id']]['appearance'] = dict(rgba=[1,1,1,1], preserve_native_diffuse=True,
                                                 roughness=.35, metallic=.5)
        if selected['id'] not in assets:
            catalog['assets'].append(copy.deepcopy(selected)); assets[selected['id']] = selected
        changes.append(dict(pot_id=pot['id'], asset_id=selected['id'],
                            sequence_index=selected['cookware_sequence_index']))
    resolved['cookware_selection'] = changes
    return changes


def verify_runtime_oil_alignment(env, resolved, tolerance=.004):
    """Measure oil against the calibrated native cavity after physics settling."""
    objects = {obj['id']: obj for obj in resolved['objects']}
    checks = []
    for effect in resolved.get('fire_effects', []):
        if not effect.get('oil_id') or not effect.get('pot_id'):
            continue
        pot = objects[effect['pot_id']]
        geometry = pot.get('cookware_geometry', {})
        if 'oil_root_offset_m' not in geometry:
            continue
        parent = env.scene.object_registry('name', pot['id'])
        oil = env.scene.object_registry('name', effect['oil_id'])
        position, orientation = parent.get_position_orientation()
        position, orientation = list(map(float, position)), list(map(float, orientation))
        actual = list(map(float, oil.get_position_orientation()[0]))
        x, y, z, w = orientation
        rotation = ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                    (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                    (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))
        expected = [position[i] + sum(rotation[i][j]*geometry['oil_root_offset_m'][j]
                                      for j in range(3)) for i in range(3)]
        error = math.dist(actual, expected)
        diameter = max(objects[effect['oil_id']]['size_m'][:2])
        inside = diameter <= geometry['oil_diameter_m'] + tolerance
        checks.append(dict(pot_id=pot['id'], oil_id=effect['oil_id'],
                           expected_center_m=expected, actual_center_m=actual,
                           center_error_m=error, diameter_m=diameter,
                           safe_diameter_m=geometry['oil_diameter_m'],
                           passed=error <= tolerance and inside))
    return dict(method='settled_native_cavity_calibration', tolerance_m=tolerance,
                passed=all(c['passed'] for c in checks), checks=checks)
