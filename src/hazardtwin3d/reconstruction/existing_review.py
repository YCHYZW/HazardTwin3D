"""Recheck published scene evidence without trusting its old approval."""
import copy
import hashlib
from pathlib import Path

from .io import load_json
from .schema import effective_asset_catalog, validate_asset_catalog, validate_scene_spec
from .asset_retrieval import retrieve_assets, default_objects_root, scene_asset_queries
from .stove_controls import verify_stove_control_mounts


def published_scene(output, reference, profile, checkpoint):
    output, reference = Path(output), Path(reference)
    required = ('scene_observation.json', 'scene_spec.json', 'resolved_scene.json',
                'render/scene.png', 'render/runtime_validation.json')
    if not all((output / name).is_file() for name in required):
        return None
    spec = load_json(output / 'scene_spec.json')
    if spec.get('scene_profile', 'generic') != profile:
        return None
    identity = Path(checkpoint.get('session', output)) / f"round_{checkpoint.get('round', 0):02d}/input_manifest.json"
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    if identity.is_file():
        if load_json(identity).get('image_sha256') != digest:
            return None
    elif not any(hashlib.sha256(p.read_bytes()).hexdigest() == digest
                 for p in output.glob('reference.*') if p.is_file()):
        return None
    return {'candidate': {'observation': load_json(output / 'scene_observation.json'), 'scene_spec': spec},
            'resolved': load_json(output / 'resolved_scene.json'),
            'catalog': load_json(output / 'asset_catalog.json') if (output / 'asset_catalog.json').is_file() else None}


def current_policy_checks(snapshot, catalog, profile, synbody_subject=None):
    candidate, resolved = snapshot['candidate'], snapshot['resolved']
    spec, observation = candidate['scene_spec'], candidate['observation']
    custom_ids = {a.get('id') for a in spec.get('custom_assets', []) if isinstance(a, dict)}
    assets = {a['id']: a for a in catalog['assets']}
    root = default_objects_root()
    for asset in (snapshot.get('catalog') or {}).get('assets', []):
        if asset['id'] in custom_ids:
            continue
        if asset.get('object_type') == 'DatasetObject':
            model = root / asset['dataset_category'] / asset['dataset_model']
            if not any((model / 'usd' / (asset['dataset_model'] + suffix)).is_file()
                       for suffix in ('.usd', '.encrypted.usd')):
                continue
        assets.setdefault(asset['id'], asset)
    catalog, search = retrieve_assets({**catalog, 'assets': list(assets.values())},
        queries=scene_asset_queries({'assets': list(assets.values())}, spec, observation),
        profile=profile, synbody_subject=synbody_subject)
    errors = []
    try:
        from .cookware_selection import bind_cookware
        expected = copy.deepcopy(spec)
        bind_cookware(expected, catalog)
        expected_refs = {o['id']: o['asset_ref'] for o in expected.get('objects', [])}
        stale_vessels = [o['id'] for o in spec.get('objects', [])
                         if o['asset_ref'] != expected_refs[o['id']]]
        if stale_vessels:
            raise ValueError('Must use the reserved cookware asset for: ' + ', '.join(stale_vessels))
        _, by_id = effective_asset_catalog(catalog, spec)
        validate_scene_spec(spec, by_id, observation, profile=profile)
    except (ValueError, KeyError, TypeError) as error:
        errors.append({'check': 'plan_consistency', 'type': 'existing_asset_policy',
                       'route': 'generator', 'objects': [], 'evidence': str(error),
                       'correction': 'Satisfy current scene validation; reuse compatible catalog assets and author only missing categories.'})
    if profile == 'kitchen_oil_fire':
        try:
            by_id = validate_asset_catalog({**catalog, 'assets': catalog['assets'] + spec.get('custom_assets', [])})
            mount = verify_stove_control_mounts(resolved, by_id)
            for check in mount['checks']:
                if not check['passed']:
                    errors.append({'check': 'stove_controls', 'type': 'stale_stove_control_mount',
                        'route': 'tool', 'objects': [check['stove_id']],
                        'evidence': f"Saved knob position {check['actual_position_m']} differs from native control-row position {check['expected_position_m']}.",
                        'correction': 'Recompile the saved scene with the corrected native marker mapping and rerender; do not move the oven handle or invent a new stove.'})
        except (ValueError, KeyError, TypeError) as error:
            errors.append({'check':'stove_controls', 'type':'stove_mount_unverified', 'route':'generator',
                           'objects':[], 'evidence':str(error), 'correction':'Restore a valid native stove and control mapping.'})
    return catalog, search, errors


def enforce_policy_failures(audit, errors):
    audit = copy.deepcopy(audit)
    for error in errors:
        audit['checks'][error['check']] = {'passed': False, 'evidence': error['evidence']}
        audit['issues'].append(error['correction'] + ' Evidence: ' + error['evidence'])
        audit.setdefault('structured_issues', []).append({k:v for k,v in error.items() if k != 'check'} | {'severity':'P1'})
    if errors:
        audit['needs_revision'] = True
    return audit
