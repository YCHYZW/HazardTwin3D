"""Deterministic replacement of authored assets in already rendered scenes."""
import copy
import fcntl
import hashlib
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .asset_retrieval import default_objects_root, retrieve_assets
from .compiler import compile_scene
from .existing_review import published_scene
from .io import load_json, write_json
from .schema import validate_asset_catalog
from .stove_controls import verify_stove_control_mounts


def categories(asset):
    return {str(c).strip().lower().replace(' ', '_') for c in
            [asset.get('category', ''), asset.get('human_asset', {}).get('kind', ''),
             *asset.get('compatible_categories', [])]} - {''}


def available(asset):
    from .asset_compatibility import dataset_import_issue
    if dataset_import_issue(asset):
        return False
    if asset.get('external_asset'):
        binding = asset['external_asset']
        return all(binding.get(key) and Path(binding[key]).is_file()
                   for key in ('usd_path', 'metadata_path'))
    if asset.get('human_asset'):
        binding = asset['human_asset']
        return all(binding.get(key) and Path(binding[key]).is_file()
                   for key in ('usd_path', 'surface_path', 'metadata_path'))
    if asset.get('object_type') != 'DatasetObject':
        return True
    name = asset['dataset_model']
    folder = default_objects_root() / asset['dataset_category'] / name / 'usd'
    return any((folder / (name + suffix)).is_file() for suffix in ('.usd', '.encrypted.usd'))


def prebuilt(asset):
    """A catalog entry alone is not evidence of an imported model."""
    return (asset.get('object_type') in ('DatasetObject', 'Robot')
            or asset.get('human_asset', {}).get('source') == 'SynBody'
            or asset.get('external_asset', {}).get('source') == 'HazardArena')


def replacement_rank(asset, size):
    # Prefer native geometry, then a similar aspect ratio. Scene dimensions,
    # yaw, positions and relations remain authored by the existing scene.
    kind = 0 if asset.get('object_type') in ('DatasetObject', 'Robot') or asset.get('human_asset') else 1
    ratios = [math.log(max(float(x), 1e-6) / float(y)) for x, y in zip(size, asset['default_size_m'])]
    mean = sum(ratios) / 3
    return kind, sum((x - mean) ** 2 for x in ratios), asset['id']


def replacement_plan(snapshot, catalog, profile, synbody_subject=None, selector=None):
    spec = copy.deepcopy(snapshot['candidate']['scene_spec'])
    observation = snapshot['candidate']['observation']
    custom = {a['id']:a for a in spec.get('custom_assets', [])}
    observed = {o['id']:o.get('category', '') for o in observation.get('objects', [])}
    supplied = {a['id']:a for a in catalog['assets'] if a['id'] not in custom}
    for asset in (snapshot.get('catalog') or {}).get('assets', []):
        if asset['id'] not in custom:
            if prebuilt(asset) and not prebuilt(supplied.get(asset['id'],{})):
                # A saved hand_target alias may already bind a particular
                # SynBody hand. Do not downgrade it to today's raw fallback.
                supplied[asset['id']] = asset
            else:
                supplied.setdefault(asset['id'], asset)
    original_assets = {**supplied, **custom}
    # Handwritten entries in a shared catalog are still authored geometry.
    # Keep plain architectural surfaces outside object-model replacement.
    architecture = {'floor', 'ground', 'wall', 'ceiling', 'countertop', 'worktop',
                    'counter', 'pedestal', 'robot_pedestal'}
    used = [o for o in spec['objects'] if not prebuilt(original_assets[o['asset_ref']])
            and original_assets[o['asset_ref']].get('category') not in architecture]
    def required_category(obj):
        return (observed.get(obj['id']) or original_assets[obj['asset_ref']].get('category', '')).strip().lower().replace(' ', '_')

    def task_geometry(obj):
        category = required_category(obj)
        return category in {'water','oil','cooking_oil','oil_surface','fire','smoke'} or (
            profile in {'electrical_hazard','water_safety'} and category in {'sink','faucet'}) or (
            profile in {'hand_risk','human_risk'} and
            original_assets[obj['asset_ref']].get('hand_geometry')=='knife_edge_v1')

    queries = set()
    for obj in used:
        if not task_geometry(obj):
            queries.update(categories(original_assets[obj['asset_ref']]))
            queries.add(required_category(obj))
    catalog, search = retrieve_assets({**catalog, 'assets':list(supplied.values())},
        queries=queries, profile=profile, synbody_subject=synbody_subject,
        include_external_inventory=False)
    validate_asset_catalog(catalog)
    replacements, retained, groups = [], [], []
    for obj in used:
        previous = original_assets[obj['asset_ref']]
        observed_category = required_category(obj)
        if task_geometry(obj):
            retained.append({'object_id':obj['id'], 'asset_id':previous['id'],
                             'reason':'task_runtime_geometry_preserved'})
            continue
        candidates = [a for a in catalog['assets'] if prebuilt(a) and observed_category and observed_category in categories(a) and available(a)]
        if selector is not None:
            # A model may inspect plausible subtypes against the reference, but
            # the category/size heuristic cannot authorize these substitutions.
            candidates = [a for a in catalog['assets'] if prebuilt(a) and available(a)
                          and categories(a) & ({observed_category} | categories(previous))]
        side = next((kind for kind in ('left_hand','right_hand') if kind in
                     ({observed_category} | categories(previous))), None)
        if side:
            candidates = [a for a in candidates if not a.get('human_asset') or a['human_asset'].get('kind') == side]
        if not candidates and selector is None:
            retained.append({'object_id':obj['id'], 'asset_id':previous['id'],
                             'reason':'no_compatible_prebuilt_model' if search['available'] else 'dataset_search_unavailable'})
            continue
        groups.append({'object':copy.deepcopy(obj), 'observed_category':observed_category,
                       'current_asset':copy.deepcopy(previous), 'candidates':copy.deepcopy(candidates)})
    selection = selector(groups, {**snapshot,'retrieval_catalog':catalog}) if groups and selector is not None else None
    if selection is not None:
        known = {a['id']:a for a in catalog['assets']}
        for group in groups:
            for asset in group['candidates']:
                if not prebuilt(asset) or not available(asset):
                    raise ValueError('Selector supplied an unavailable/non-prebuilt candidate')
                known.setdefault(asset['id'], asset)
        catalog = {**catalog, 'assets':list(known.values())}
        validate_asset_catalog(catalog)
    decisions = {}
    if selection is not None:
        expected = {g['object']['id'] for g in groups}
        for item in selection.get('selections', []):
            name = item.get('object_id')
            if name not in expected or name in decisions:
                raise ValueError(f'Invalid/duplicate asset selection object: {name}')
            if not isinstance(item.get('reason'), str) or not item['reason'].strip():
                raise ValueError('Asset selections require an evidence-based reason')
            if 'asset_ref' not in item:
                raise ValueError('Asset selections require an explicit candidate ID or null')
            decisions[name] = item
        if set(decisions) != expected:
            raise ValueError('Model must select or explicitly retain every candidate object')
    elif groups and selector is not None:
        raise ValueError('Asset selector did not return a selection report')
    for group in groups:
        obj = next(o for o in spec['objects'] if o['id']==group['object']['id'])
        previous, candidates = group['current_asset'], group['candidates']
        size = obj.get('size_m', previous['default_size_m'])
        if selector is None:
            # Pure planning helper used by offline callers/tests. Launchers
            # always supply the model selector; model failures never fall back.
            chosen = min(candidates, key=lambda a:replacement_rank(a, size))
        else:
            decision = decisions[obj['id']]
            if decision.get('asset_ref') is None:
                retained.append({'object_id':obj['id'], 'asset_id':previous['id'],
                                 'reason':'model_kept_original', 'evidence':decision['reason']})
                continue
            chosen = next((a for a in candidates if a['id']==decision['asset_ref']), None)
            if chosen is None:
                raise ValueError(f"Model selected an asset outside the supplied candidates: {decision['asset_ref']}")
        selected_model_id = chosen['id']
        if selector is not None and chosen['category'] != previous['category']:
            # Dataset identity stays in dataset_category/dataset_model (or USD
            # binding); task logic must keep the object's existing semantic role.
            chosen = copy.deepcopy(chosen)
            chosen.update(id=f"migrated_{obj['id']}_{selected_model_id}",category=previous['category'])
            chosen['compatible_categories'] = list(dict.fromkeys([
                *chosen.get('compatible_categories',[]), previous['category'], group['observed_category']]))
            catalog['assets'].append(chosen)
        replacements.append({'object_id':obj['id'], 'old_asset_ref':obj['asset_ref'],
                             'new_asset_ref':chosen['id'], 'object_type':chosen.get('object_type','PrimitiveObject'),
                             'selected_model_asset_ref':selected_model_id,
                             'source':chosen.get('external_asset', chosen.get('human_asset', {})).get('source',
                                 'BEHAVIOR' if chosen.get('object_type')=='DatasetObject' else 'OmniGibson'),
                             **({'reason':decisions[obj['id']]['reason']} if selector is not None else {}),
                             'runtime_object_type':'USDObject' if chosen.get('external_asset') or chosen.get('human_asset')
                                 else chosen.get('object_type','PrimitiveObject')})
        obj['asset_ref'] = chosen['id']
        # Explicitly retain dimensions even when the original object inherited
        # them from its old custom definition.
        obj.setdefault('size_m', list(previous['default_size_m']))
    referenced = {o['asset_ref'] for o in spec['objects']}
    removed = [name for name in custom if name not in referenced] if replacements else []
    if replacements:
        spec['custom_assets'] = [a for a in spec.get('custom_assets', []) if a['id'] in referenced]
    report = {'scope':'custom_assets_only', 'replacement_policy':'installed_prebuilt_models_only',
              'includes_handwritten_catalog_assets':True,
              'selection_mode':'model' if selector is not None else 'deterministic',
              'model_calls':selection.get('model_calls',1) if selection is not None else 0,
              'selection_report':selection, 'visual_reaudited':False,
              'replacements':replacements, 'retained_custom_assets':retained,
              'removed_custom_assets':removed, 'asset_search':search}
    return spec, catalog, report


def compile_existing_candidate(spec, catalog):
    """Compile preserved legacy definitions without applying new-authoring rules.

    This adapter is only for an existing scene's asset migration. New-scene
    validation still requires compatible catalog reuse and supported fields.
    """
    compile_spec = copy.deepcopy(spec)
    referenced = {o['asset_ref'] for o in spec['objects']}
    definitions = [a for a in compile_spec.get('custom_assets', []) if a['id'] in referenced]
    compile_spec['custom_assets'] = []
    lighting = compile_spec.get('lighting') or {}
    # These historical names were never read by the current renderer. Keep
    # them in the published declarative spec, without introducing a new light
    # exposure or ambient setting during an asset-only update.
    ignored = {key:lighting.pop(key) for key in ('ambient_intensity','exposure_ev') if key in lighting}
    compatibility = dict(preserved_legacy_asset_ids=[a['id'] for a in definitions],
                         inactive_legacy_lighting_fields=ignored)
    resolved = compile_scene(compile_spec, {**catalog, 'assets':catalog['assets']+definitions})
    return resolved, compatibility


def migrate_existing_scene(reference, output, profile, catalog, renderer, *, acquire_lock=True, selector=None):
    """Return None only when no matching complete scene exists.

    Changed candidates compile/render in a separate directory. Failed migration
    leaves the published scene and its original approval untouched.
    """
    reference, output = Path(reference).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if acquire_lock:
        with (output / '.run.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another task owns this scene output') from error
            return migrate_existing_scene(reference, output, profile, catalog, renderer, acquire_lock=False, selector=selector)
    checkpoint_path = output / 'checkpoint.json'
    checkpoint = load_json(checkpoint_path) if checkpoint_path.is_file() else {}
    snapshot = published_scene(output, reference, profile, checkpoint)
    if snapshot is None:
        return None
    subject_file = output / 'synbody_selection.json'
    subject = load_json(subject_file).get('subject') if subject_file.is_file() else None
    original_catalog=copy.deepcopy(catalog)
    try:
        spec, catalog, report = replacement_plan(snapshot, catalog, profile, subject, selector=selector)
    except Exception as error:
        write_json(output/'asset_review.json', dict(scope='custom_assets_only', status='failed',
            phase='asset_selection', error=str(error), original_scene_preserved=True))
        raise
    report.update(image_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                  checked_at=datetime.now(timezone.utc).isoformat())
    report_path = output / 'asset_review.json'
    if any(a['reason']=='dataset_search_unavailable' for a in report['retained_custom_assets']):
        report.update(status='search_unavailable', original_scene_preserved=True)
        write_json(report_path, report)
        raise RuntimeError('Cannot verify missing asset categories: configured dataset is unavailable')
    mount_refresh = False
    if profile == 'kitchen_oil_fire':
        by_id = validate_asset_catalog({**catalog, 'assets':catalog['assets'] + snapshot['candidate']['scene_spec'].get('custom_assets', [])})
        mount_refresh = not verify_stove_control_mounts(snapshot['resolved'], by_id)['passed']
    report['stove_mount_refresh'] = mount_refresh
    if not report['replacements'] and not mount_refresh:
        report.update(status='unchanged', rerendered=False,
                      scene_spec_sha256=hashlib.sha256((output/'scene_spec.json').read_bytes()).hexdigest(),
                      render_sha256=hashlib.sha256((output/'render/scene.png').read_bytes()).hexdigest())
        write_json(report_path, report)
        print(f"[assets] {output.name}: no asset replacements; kept existing render; model calls={report['model_calls']}", flush=True)
        return output / 'render/scene.png'
    if mount_refresh and not report['replacements']:
        referenced = {o['asset_ref'] for o in spec['objects']}
        report['removed_custom_assets'] = [a['id'] for a in spec.get('custom_assets', []) if a['id'] not in referenced]
        spec['custom_assets'] = [a for a in spec.get('custom_assets', []) if a['id'] in referenced]
    session = output / 'asset_migrations' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    for round_index in range(2):
        stage=session/f'round_{round_index:02d}'
        stage.mkdir(parents=True)
        report['migration_directory']=str(stage)
        write_json(stage/'original_scene_spec.json',snapshot['candidate']['scene_spec'])
        write_json(stage/'scene_spec.json',spec)
        write_json(stage/'scene_observation.json',snapshot['candidate']['observation'])
        write_json(stage/'asset_catalog.json',catalog)
        write_json(stage/'asset_search.json',report['asset_search'])
        write_json(stage/'input_manifest.json',dict(image_sha256=report['image_sha256'],scene_profile=profile))
        resolved=None
        try:
            resolved,compatibility=compile_existing_candidate(spec,catalog)
            report['legacy_compile_compatibility']=compatibility
            write_json(stage/'resolved_scene.json',resolved)
            write_json(stage/'scene_config.json',resolved['omnigibson_config'])
            renderer(stage/'resolved_scene.json',stage/'render')
            runtime=load_json(stage/'render/runtime_validation.json')
            if runtime.get('runtime_validation')!='passed' or not (stage/'render/scene.png').is_file():
                raise RuntimeError(runtime.get('error') or 'Asset replacement did not produce a verified runtime/render')
            break
        except Exception as error:
            runtime_path=stage/'render/runtime_validation.json'
            failure=(load_json(runtime_path).get('error') if runtime_path.is_file() else None) or str(error)
            report.update(status='failed',error=failure,original_scene_preserved=True)
            write_json(stage/'asset_review.json',report)
            from .asset_runtime_feedback import runtime_asset_feedback
            feedback=runtime_asset_feedback(failure,resolved,report['replacements']) if resolved is not None else None
            if round_index==0 and feedback and callable(getattr(selector,'reconsider_runtime',None)):
                previous_report,previous_catalog=copy.deepcopy(report),catalog
                print(f"[assets] Runtime rejected asset choice; reconsidering {feedback['affected_object_ids']}",flush=True)
                try:
                    retry=lambda groups,snap:selector.reconsider_runtime(groups,snap,feedback,previous_report,previous_catalog)
                    spec,catalog,report=replacement_plan(snapshot,original_catalog,profile,subject,selector=retry)
                    report.update(image_sha256=previous_report['image_sha256'],checked_at=previous_report['checked_at'],
                        stove_mount_refresh=mount_refresh,model_calls=previous_report['model_calls']+report['model_calls'],
                        runtime_retry_history=[dict(directory=str(stage),error=failure,feedback=feedback)])
                    if not report['replacements'] and not mount_refresh:
                        report.update(status='unchanged',rerendered=False,original_scene_preserved=True,
                            runtime_rejected_replacements=True,
                            scene_spec_sha256=hashlib.sha256((output/'scene_spec.json').read_bytes()).hexdigest(),
                            render_sha256=hashlib.sha256((output/'render/scene.png').read_bytes()).hexdigest())
                        write_json(report_path,report)
                        return output/'render/scene.png'
                    continue
                except Exception as retry_error:
                    report=previous_report
                    report['runtime_retry_error']=str(retry_error)
                    write_json(report_path,report)
                    raise RuntimeError(f'Asset-only runtime recovery failed; original scene preserved: {retry_error}') from retry_error
            write_json(report_path,report)
            raise RuntimeError(f'Asset migration failed; original scene preserved: {failure}') from error
    from .checkpoint_restart import archive_incompatible_run
    archive = archive_incompatible_run(output, checkpoint, 'asset_reuse_only',
        reason='Replace authored assets with installed catalog assets',
        action='model_selected_asset_migration' if selector is not None else 'deterministic_asset_migration')
    report.update(status='passed', rerendered=True, original_archive=str(archive),
                  scene_spec_sha256=hashlib.sha256((stage/'scene_spec.json').read_bytes()).hexdigest(),
                  render_sha256=hashlib.sha256((stage/'render/scene.png').read_bytes()).hexdigest())
    write_json(stage / 'asset_review.json', report)
    # Previous visual approval belongs to the archived image. Runtime verification
    # of a replacement is deliberately published under a narrower acceptance scope.
    validation = {'status':'asset_migration_verified', 'acceptance_scope':'asset_reuse_only',
                  'runtime_validation':'passed', 'independent_audit':'not_repeated'}
    write_json(stage / 'validation.json', validation)
    for name in ('scene_spec.json','scene_observation.json','resolved_scene.json','scene_config.json',
                 'asset_catalog.json','asset_search.json','input_manifest.json','validation.json','asset_review.json'):
        shutil.copy2(stage / name, output / name)
    shutil.copytree(stage / 'render', output / 'render', dirs_exist_ok=True)
    runtime['render'] = str(output / 'render/scene.png')
    write_json(output / 'render/runtime_validation.json', runtime)
    write_json(checkpoint_path, {'status':'asset_migration_verified', 'phase':'assets_verified',
        'session':str(session), 'round':round_index, 'candidate':{'observation':snapshot['candidate']['observation'],'scene_spec':spec},
        'resolved':resolved, 'acceptance_scope':'asset_reuse_only'})
    print(f"[assets] {output.name}: replaced {len(report['replacements'])} authored object(s); runtime verified; model calls={report['model_calls']}", flush=True)
    return output / 'render/scene.png'
