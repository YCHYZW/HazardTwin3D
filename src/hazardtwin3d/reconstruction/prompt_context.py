"""Compact model-facing views; full artifacts remain available on disk."""
import copy
import json


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def catalog_summary(catalog):
    fields = ('id','category','compatible_categories','object_type','primitive_type',
              'dataset_category','dataset_model','robot_type','default_size_m','fixed_base',
              'visual_only','smooth_faucet','support_surface_offset_z_ratio','rgba','roughness','metallic','authoring_reason',
              'water_control_geometry','hand_geometry','description',
              'cookware_sequence_index','cookware_geometry')
    summaries = []
    for asset in catalog['assets']:
        summary = {key:asset[key] for key in fields if key in asset}
        from .asset_compatibility import dataset_import_issue
        if dataset_import_issue(asset):summary['runtime_import_issue']=dataset_import_issue(asset)
        if asset.get('external_asset'):
            summary['external_asset']={key:asset['external_asset'][key] for key in
                ('source','source_xml','native_size_m','runtime_verified') if key in asset['external_asset']}
        if asset.get('human_asset'):
            summary['human_asset'] = {key:asset['human_asset'][key] for key in
                ('source','subject','kind','pose','native_size_m','runtime_verified') if key in asset['human_asset']}
        summaries.append(summary)
    return {'assets':summaries}


def audit_evidence(observation, spec, resolved, runtime):
    compiled = copy.deepcopy(resolved)
    config = compiled.pop('omnigibson_config', {})
    logical_ids = {obj['id'] for obj in compiled.get('objects', [])}
    compiled['engine_inventory'] = {
        'robots':config.get('robots', []),
        'objects':[{key:obj[key] for key in ('name','type','category','model','fixed_base','visual_only','include_default_states') if key in obj}
                   for obj in config.get('objects', []) if obj.get('name') in logical_ids]}
    provenance = compiled.get('configuration_provenance')
    if isinstance(provenance, dict):
        compiled['configuration_provenance'] = {key:value for key,value in provenance.items() if key != 'source'}
    compiled.pop('material_bindings', None)  # Logical object appearance and actual render remain.
    for obj in compiled.get('objects', []):
        obj.pop('engine_objects', None)
    # Planned identities/relations and pose differences remain independently auditable.
    plan = {key:copy.deepcopy(value) for key,value in spec.items() if key != 'custom_assets'}
    plan['custom_assets'] = catalog_summary({'assets':spec.get('custom_assets', [])})['assets']
    return {'observation':observation, 'planned_scene':plan, 'compiled_scene':compiled, 'runtime_validation':runtime}


REVISION_SYSTEM = '''You are the image-to-scene generator revising the supplied full candidate.
Image 1 is the authoritative reference; another image, if supplied, is the previous actual simulation render.
Return declarative JSON only. Prefer {"patch":{...}}, or a complete {"observation":{...},"scene_spec":{...}} when object additions/removals require it.
For new scenario objects use patch.objects_add=[complete object definitions], with scenario_ IDs, matching source_observation_id, and source_kind=scenario; update relations in the same patch. Use only valid catalog assets and stay within scene budgets. Removing or renaming observed objects requires a complete candidate.
Patch objects using an object keyed by existing ID, for example {"objects":{"utensil_holder":{"position_m":[0.5,1.0,0.8]}}}; do not return a list for patch.objects. Allowed fields: position_m, size_m, yaw_deg, asset_ref, appearance, relative_pose. appearance and relative_pose merge their supplied fields.
Patch may merge camera, lighting, robot; add/remove relations with relations_add/relations_remove; partially update observation fields (observation.objects is merged by id); replace relation_assumptions and framing_priority; append custom_assets_add without overwriting assets. To repair existing custom asset definitions use custom_assets keyed by asset ID with partial fields, or a list of asset records with id; omitted assets survive. When migrating an old authored object to a supplied asset, patch its asset_ref and explicitly remove the unused custom definition with custom_assets_remove=[asset_id]. Removing a still-referenced custom asset is rejected. Asset schemas and budgets still apply.
Observation dictionaries merge recursively, preserving omitted sibling fields. Patch assumptions and unresolved with lists of strings when needed.
Preserve correct observed IDs, source provenance, and reference-specific layout. Never hide errors by deleting observed objects or inventing evidence.
Every observed object must remain reconstructed. Only kitchen_oil_fire, electrical_hazard, falling_risk, water_safety, hand_risk and human_risk permit explicit scenario_ additions with source_kind=scenario.
Physical relations are supported_by, attached_to, contained_in. relative_pose={parent,position_m,yaw_deg} must agree with a physical relation.
For every supported_by or contained_in relation, provide the parent/child identity and
an approximate visual placement only. The framework computes the final contact point
from the two footprints and records a deterministic support_anchor repair. Do not
guess exact burner, tabletop, shelf, basin, or container coordinates to compensate
for contact; do not move structural/reference objects merely to make a relation fit.
Unobserved physical relations require relation_assumptions=[{subject,predicate,object,reason}]; hypotheses are not observation facts.
Use existing allowed assets or bounded declarative primitive assets. The catalog is a summary; omitted asset internals are supplied by the framework.
For kitchen_oil_fire keep one native FrankaPanda, native stove/pot and oil contained_in pot supported_by stove. Every stove receives an automatic physical knob; do not duplicate it.
Multiple pots may share a stove. Preserve all observed pots and their support relations. Each pot has its own thermal effect driven by the stove's shared valve; only pots containing oil develop an oil fire. Never move a pot to a cabinet to avoid a fire binding.
Both every pot approach (pot top +0.08m) and knob approach must be within 0.75m of the supported robot base, preferably <=0.65m. When validation provides a suggested base position, apply it by moving the robot asset and its pedestal/support as one group; keep the robot entry synchronized and recheck both pot and knob. This is partial evidence, not collision-free IK.
For native ykretu stove the knob faces LOCAL +X, mount=[0.483521*size_x+0.012,-0.283359*size_y,0.219401*size_z] relative to its bbox center (native control row, above the oven handle), approach another +0.10m. Reserve an 8cm-wide corridor extending 22cm outward. Initial OFF.
Move supports with the robot and keep knob and pot access clear. Generic scenes do not require kitchen objects.
Final compilation may resolve support heights, aim the arm and guard camera framing; do not mistake documented repairs for new reference evidence.
Fix all concrete feedback while leaving correct objects unchanged. Do not claim mesh contact, full IK or action execution without runtime evidence.'''

REVISION_SYSTEM += '\nOptional layout_preferences: [{subject,object,gap_m,max_shift_m,reason}]; patch replaces the list. Close only reference-supported furniture/appliance gaps, preserve aisles and gripper clearance. Framework attempts bounded group translations and reports skipped preferences.'
