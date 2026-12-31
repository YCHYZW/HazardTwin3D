"""Search installed assets; appliances require explicit prebuilt substitutions."""
import copy
import math
import os
import re
from itertools import zip_longest
from pathlib import Path

from .io import load_json
from .runtime_paths import SHARED_BEHAVIOR_DATA_PATH
from .asset_compatibility import dataset_import_issue

# Explicit category families: candidates retain their real dataset category so
# the generator must still choose the shape supported by the reference.
# Missing appliance types use explicitly reported prebuilt appliance substitutions.
CATEGORY_ALIASES = {
    'office_chair': ('swivel_chair',), 'chair': ('straight_chair',),
    'table': ('breakfast_table', 'conference_table', 'console_table'),
    'dining_table': ('breakfast_table',), 'round_table': ('pedestal_table',),
    'lower_cabinet': ('bottom_cabinet',), 'upper_cabinet': ('top_cabinet',),
    'kitchen_cabinet': ('bottom_cabinet', 'top_cabinet'),
    'cabinet': ('bottom_cabinet', 'top_cabinet', 'metal_bottom_cabinet'),
    'cup': ('coffee_cup', 'teacup', 'mug'),
    'spoon': ('tablespoon', 'teaspoon', 'soupspoon', 'wooden_spoon'),
    'pot': ('stockpot', 'saucepot', 'copper_pot'),
    'scissors': ('shears',),
    'paper_towel_roll': ('paper_towel',),
    'trash_bin': ('trash_can',), 'waste_bin': ('trash_can',),
}

# These are component searches, not claims that one fruit or spoon is a group.
GROUP_ASSET_QUERIES = {
    'produce_group': ('cucumber', 'lemon', 'orange', 'beefsteak_tomato', 'lime', 'vidalia_onion'),
    'food_preparation_items': ('cucumber', 'lemon', 'orange', 'beefsteak_tomato', 'tray'),
    'utensil_holder': ('teacup', 'wooden_spoon', 'spatula'),
    'kitchen_utensils': ('wooden_spoon', 'spatula', 'tablespoon', 'tongs'),
    'hanging_kitchen_utensils': ('wooden_spoon', 'spatula', 'tablespoon'),
    'condiment_set': ('salt_shaker', 'pepper_shaker', 'bottle_of_seasoning'),
}


def default_objects_root():
    configured = os.environ.get('OMNIGIBSON_DATA_PATH')
    local = Path(__file__).resolve().parents[2] / 'assets/behavior'
    dataset = (Path(configured) if configured else local if (local/'behavior-1k-assets/objects').is_dir()
               else SHARED_BEHAVIOR_DATA_PATH if (SHARED_BEHAVIOR_DATA_PATH/'behavior-1k-assets/objects').is_dir()
               else Path(__file__).resolve().parents[3]/'behavior_runtime/datasets')
    if dataset.name == 'behavior-1k-assets':
        return dataset/'objects'
    return dataset/'behavior-1k-assets/objects'


def inspect_hazardarena_assets(assets_root=None):
    """Inventory a foreign source without advertising incompatible models.

    HazardArena uses MuJoCo MJCF, whereas our catalog consumes OmniGibson
    objects. File presence alone does not establish task geometry, scale,
    materials, articulation, or collisions suitable for this simulator.
    """
    configured = assets_root if assets_root is not None else os.environ.get('HAZARDARENA_ASSETS_PATH')
    downloaded = Path(str(Path(__file__).resolve().parents[2] / 'assets/hazardarena'))
    root = (Path(configured).expanduser() if configured else downloaded if downloaded.is_dir() else
            Path(__file__).resolve().parents[3]/'HazardArena/HazardArena/assets')
    report = {'source': 'HazardArena', 'assets_root': str(root),
              'available': root.is_dir(), 'selectable': False,
              'format_counts': {}, 'object_categories': []}
    if not root.is_dir():
        report['decision'] = 'assets_not_installed'
        return report
    manifest = root/'hazardarena_usd/conversion_manifest.json'
    if manifest.is_file():
        report.update(decision='converted_index_available', conversion_manifest=str(manifest))
        return report
    extensions = {'.xml', '.obj', '.stl', '.ply', '.glb', '.gltf', '.usd', '.usda', '.usdc', '.png', '.jpg', '.jpeg'}
    for path in root.rglob('*'):
        suffix = path.suffix.lower()
        if path.is_file() and suffix in extensions:
            report['format_counts'][suffix] = report['format_counts'].get(suffix, 0) + 1
    meshes = root/'obj/meshes'
    if meshes.is_dir():
        report['object_categories'] = sorted(p.name for p in meshes.iterdir() if p.is_dir())
    report['decision'] = ('requires_verified_omnigibson_import' if report['format_counts']
                          else 'no_asset_files')
    return report


def scene_asset_queries(catalog, spec, observation=None):
    """Include scenario additions and compatibility names in installed-asset search."""
    assets = {a['id']: a for a in catalog['assets']}
    queries = {o.get('category', '') for o in (observation or {}).get('objects', [])}
    selected = [assets.get(o.get('asset_ref'), {}) for o in spec.get('objects', [])]
    selected += [a for a in spec.get('custom_assets', []) if isinstance(a, dict)]
    for asset in selected:
        queries.add(asset.get('category', ''))
        queries.update(asset.get('compatible_categories', []))
    from .appliance_assets import appliance_requirement
    for obj in spec.get('objects', []):
        requirement = appliance_requirement(obj, assets.get(obj.get('asset_ref'), {}), spec.get('scene_profile'))
        if requirement:
            queries.add(requirement)
    for category in list(queries):
        queries.update(GROUP_ASSET_QUERIES.get(category, ()))
    return sorted(q for q in queries if isinstance(q, str) and q)


def retrieve_assets(catalog, queries=None, objects_root=None, max_models=3, hazardarena_assets_root=None, profile=None, synbody_subject=None,
                    include_external_inventory=True):
    """Search matching models, then explicit prebuilt substitutes for appliances.

    The input catalog is copied. Non-appliance procedural assets remain eligible
    when permitted by schema. Additional dataset candidates need a real USD and
    valid metric metadata; appliance substitutes retain real model identities.
    """
    result=copy.deepcopy(catalog)
    if catalog.get("discover_external_assets") is False:
        return result, {"available": False, "queries": [], "external_sources": [], "discovery": "disabled"}
    if synbody_subject is not None:
        result['assets']=[a for a in result['assets'] if not (
            a['id'].startswith('synbody_') and a.get('human_asset', {}).get('source')=='SynBody')]
    body_categories={'person','human','human_body','man','woman'}
    if profile=='hand_risk':
        result['assets']=[a for a in result['assets'] if a['category'] not in body_categories
                          and a.get('hand_geometry')!='human_body_v1'
                          and a.get('human_asset',{}).get('kind')!='body']
    root=Path(objects_root) if objects_root is not None else default_objects_root()
    if queries is None:
        queries={category for asset in catalog['assets'] for category in
                 [asset['category'], *asset.get('compatible_categories',[])]}
    normalized=sorted({query.strip().lower().replace(' ','_') for query in queries if isinstance(query,str)})
    if profile=='hand_risk':
        normalized=[q for q in normalized if q not in body_categories]
    report={'objects_root':str(root), 'available':root.is_dir(), 'queries':[],
            'external_sources': [inspect_hazardarena_assets(hazardarena_assets_root)] if include_external_inventory else []}
    report['incompatible_models']=[dict(asset_id=a['id'],reason=dataset_import_issue(a))
                                   for a in result['assets'] if dataset_import_issue(a)]
    from .hazardarena import converted_assets as hazardarena_converted_assets
    converted, conversion_report = hazardarena_converted_assets(normalized, hazardarena_assets_root, max_models)
    known = {a['id'] for a in result['assets']}
    result['assets'].extend(a for a in converted if a['id'] not in known)
    if conversion_report['available']:
        report['external_sources'] = [s for s in report['external_sources'] if s['source']!='HazardArena']
        report['external_sources'].append(conversion_report)
    if synbody_subject is not None or {'person','human','human_body','man','woman','human_hand','hand','left_hand','right_hand'} & set(normalized):
        from .synbody import converted_assets, attach_to_catalog
        human_assets, human_report = converted_assets(max_subjects=None if synbody_subject is not None else max_models,
                                                      selected_subject=synbody_subject)
        if synbody_subject is not None:
            human_assets=[a for a in human_assets if a['human_asset']['subject']==synbody_subject]
            if not human_assets:
                raise ValueError('Selected SynBody subject is unavailable: ' + synbody_subject)
            human_report.update(selected_subject=synbody_subject, selection_policy='ascending_subject_id_wrap',
                                asset_ids=[a['id'] for a in human_assets])
        if profile=='hand_risk':
            human_assets=[a for a in human_assets if a['human_asset']['kind'] in {'left_hand','right_hand'}]
            human_report['asset_ids']=[a['id'] for a in human_assets]
        report['external_sources'].append(human_report)
        attach_to_catalog(result, human_assets)
    existing={a['id'] for a in result['assets']}
    for category in normalized:
        if not re.fullmatch(r'[a-z][a-z0-9_]*',category):
            continue
        suitable=[a for a in result['assets'] if category in
                  [a['category'],*a.get('compatible_categories',[])]]
        record={'category':category,'catalog_asset_ids':[a['id'] for a in suitable], 'retrieved_asset_ids':[]}
        report['queries'].append(record)
        if any(a.get('object_type') == 'Robot' or a.get('smooth_faucet') for a in suitable):
            record['decision']='reuse_existing_native_or_procedural_asset'
            continue
        native_ids = [a['id'] for a in suitable if a.get('object_type') == 'DatasetObject' and not dataset_import_issue(a)]
        search_categories = (category, *CATEGORY_ALIASES.get(category, ()))
        record['searched_categories'] = list(search_categories)
        groups = [[(native_category, model) for model in sorted((root/native_category).iterdir())]
                  for native_category in search_categories if (root/native_category).is_dir()]
        # Give each supported family a candidate instead of filling all slots
        # with alphabetically first models from a single family.
        candidates = [candidate for row in zip_longest(*groups) for candidate in row if candidate is not None]
        if not candidates:
            record['decision']=('reuse_existing_native_or_procedural_asset' if native_ids else
                                'no_matching_dataset_category; use_catalog_or_author_missing_geometry')
            continue
        for native_category, model in candidates:
            issue=dataset_import_issue(dict(dataset_category=native_category,dataset_model=model.name))
            if issue:
                report['incompatible_models'].append(dict(category=native_category,model=model.name,reason=issue))
                continue
            if len(native_ids) + len(record['retrieved_asset_ids'])>=max_models:
                break
            if not model.is_dir() or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',model.name):
                continue
            if not ((model/'usd'/f'{model.name}.usd').is_file() or
                    (model/'usd'/f'{model.name}.encrypted.usd').is_file()):
                continue
            try:
                size=load_json(model/'misc/metadata.json')['bbox_size']
            except (OSError,KeyError,ValueError):
                continue
            if (not isinstance(size,list) or len(size)!=3 or any(
                    isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in size)):
                continue
            identifier=f'retrieved_{native_category}_{model.name}'
            if identifier in existing or any(a.get('dataset_category') == native_category
                    and a.get('dataset_model') == model.name for a in suitable):
                continue
            result['assets'].append(dict(id=identifier,category=native_category,compatible_categories=list(dict.fromkeys([native_category,category])),
                object_type='DatasetObject',dataset_category=native_category,dataset_model=model.name,
                default_size_m=size,rgba=[.5,.5,.5,1],roughness=.45,metallic=0,fixed_base=True))
            existing.add(identifier);record['retrieved_asset_ids'].append(identifier)
        record['decision']=('dataset_candidates_available' if record['retrieved_asset_ids'] else
                            'reuse_existing_native_or_procedural_asset' if native_ids else
                            'no_verified_dataset_model; use_catalog_or_author_missing_geometry')
    # Appliances must never fall back to handwritten primitive geometry.
    # Prefer matching native assets; otherwise advertise an explicit substitution
    # while retaining the replacement's real dataset category and model ID.
    from .appliance_assets import is_appliance_category, APPLIANCE_FALLBACK_CATEGORIES
    for record in report['queries']:
        category = record['category']
        if not is_appliance_category(category):
            continue
        compatible = [a for a in result['assets'] if a.get('object_type') == 'DatasetObject'
                      and not dataset_import_issue(a) and is_appliance_category(a.get('dataset_category'))
                      and category in [a['category'], *a.get('compatible_categories', [])]]
        if compatible:
            record['native_required'] = True
            continue
        alternatives = [a for a in result['assets'] if a.get('object_type') == 'DatasetObject'
                        and is_appliance_category(a.get('dataset_category')) and not dataset_import_issue(a)]
        for native_category in APPLIANCE_FALLBACK_CATEGORIES:
            directory = root / native_category
            if not directory.is_dir():
                continue
            for model in sorted(directory.iterdir()):
                if not model.is_dir() or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', model.name):
                    continue
                if dataset_import_issue(dict(dataset_category=native_category, dataset_model=model.name)):
                    continue
                if not any((model / 'usd' / (model.name + suffix)).is_file() for suffix in ['.usd', '.encrypted.usd']):
                    continue
                try:
                    size = load_json(model / 'misc/metadata.json')['bbox_size']
                    if not isinstance(size, list) or len(size) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in size):
                        continue
                except (OSError, KeyError, ValueError):
                    continue
                if any(a.get('dataset_category') == native_category and a.get('dataset_model') == model.name for a in alternatives):
                    continue
                alternatives.append(dict(id=f'retrieved_{native_category}_{model.name}', category=native_category,
                    object_type='DatasetObject', dataset_category=native_category, dataset_model=model.name,
                    default_size_m=size, rgba=[1,1,1,1], roughness=.45, metallic=.05, fixed_base=True))
                if len(alternatives) >= max_models:
                    break
            if len(alternatives) >= max_models:
                break
        substituted = []
        for candidate in alternatives[:max_models]:
            candidate['compatible_categories'] = list(dict.fromkeys([
                candidate['category'], *candidate.get('compatible_categories', []), category]))
            if candidate['id'] not in existing:
                result['assets'].append(candidate); existing.add(candidate['id'])
                record['retrieved_asset_ids'].append(candidate['id'])
            substituted.append(candidate['id'])
        record.update(native_required=True, substitution_asset_ids=substituted,
                      decision='native_appliance_substitution_available' if substituted else
                               'no_native_appliance_available; install_existing_assets; procedural_appliances_forbidden')
    return result,report


ASSET_SELECTION_GUIDANCE = """
The framework has searched the installed dataset by semantic category before this
request. Prioritize models already built by dataset authors: installed BEHAVIOR
DatasetObjects, converted HazardArena USD models, simulator robots, and converted SynBody meshes. A handwritten
Cube/Cylinder/detail_parts entry remains procedural geometry even if it appears
in the supplied catalog; it does not count as a prebuilt external model.
For non-appliance objects only, use such geometry when no compatible prebuilt model is available.
For each object select a compatible existing asset and adapt scene parameters.
ELECTRICAL APPLIANCES: never author a Cube, Cylinder, Sphere, detail_parts, or a
custom mesh to stand in for an appliance, even when no matching subtype exists.
Use a matching prebuilt appliance first. If unavailable or ambiguous, select one
of the provided existing appliance substitutions and record the substitution in
assumptions; retain its real dataset category/model. If no prebuilt appliance is
available, report the missing asset instead of fabricating geometry. This rule
also covers appliance housings labeled generic_box. Never invent model IDs.
STRICT REUSE: if a compatible supplied or retrieved asset exists, you MUST reuse
it. For non-appliance objects, custom assets are allowed ONLY when the searched catalog has no compatible
asset for the required category. Different shape details, color, scale, placement,
or an authoring_reason never waive this rule. Validation rejects authored
replacements and lists existing candidate IDs.
For a local revision, replace the object's asset_ref and remove its now-unused
authored definition with custom_assets_remove; leaving an obsolete custom
definition behind still violates the reuse rule.
You MUST select compatible native meshes over generic catalog cubes/cylinders for furniture, containers and manufactured objects,
including tables, shelves and trays. Primitive architecture remains appropriate
for walls, floors and plain structural slabs. A trusted smooth_faucet asset
already supplies its curve in the renderer, so sphere-chain recreation is unnecessary.
Calibrated knife_edge_v1 injury geometry and verified water controls retain their
special task bindings; an unverified mesh must not silently replace those bindings.
In kitchen_oil_fire, cookware_sequence_index marks the framework-reserved native
vessel for this scene. Use it for stove-supported cooking vessels, preserve its
native proportions and handles, and plan clearance using its supplied dimensions.
The framework places oil at the bowl center using cookware_geometry; do not add
procedural handles or replace the reserved vessel with the old stockpot default.
Use individual installed fruit, vegetable and utensil models to build observed
groups. Group labels such as produce_group or utensil_holder do not authorize
sphere/cylinder substitutes when their components exist. Keep an actual cup or
holder and separate spoon/spatula assets; orientation_xyzw supports tilted or
upright native meshes. Preserve support and avoid oversized, floating contents.
Office chairs may be supplied as swivel_chair assets; reuse those native meshes.
For a compound procedural chair, never render its full-size bounding Cube/Cylinder:
use a transparent parent (rgba alpha=0) and explicit seat, backrest and legs/column
parts. An opaque full-chair cylinder hides the intended structure and is invalid.
HazardArena converted models appear as hazardarena_* entries with external_asset
bindings and load as USDObject, preserving their materials and collision meshes.
Their PrimitiveObject placeholder is schema transport, not procedural geometry.
Never use raw HazardArena XML paths as OmniGibson dataset IDs. Conversion does
not imply runtime verification: each changed scene still needs a successful render.
For hand/human, supplied human_asset entries are converted SynBody meshes with
textures and regional collision proxies. Prefer them over authored primitive
people/hands. Use explicit *_left_hand / *_right_hand variants when known.
Keep native proportions: set body height or hand length; the compiler uses
uniform scaling. Preserve baked skin/clothing textures rather than tinting all
materials. Conversion is static; do not assume animation or runtime validation.
"""

# Shared authoring exception: task-specific robot supports may need custom dimensions.
ASSET_SELECTION_GUIDANCE += "\nException: robot_pedestal, pedestal and robot_support may use custom primitive assets despite existing catalog matches; declare a concrete authoring_reason."
