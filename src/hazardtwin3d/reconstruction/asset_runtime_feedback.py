"""Bounded asset-only recovery from real simulation evidence."""
import re


def runtime_asset_feedback(error, resolved, replacements):
    text=str(error)
    supported=any(token in text for token in (
        'initial tabletop placement','initial body proximity','Declared supports remained unstable',
        'Invalid joint axis','endpoint IK failed','ParticleApplier','Hand/knife initialization',
        'hand/human settled','workspace obstructed'))
    if not supported:
        return None
    changed={r['object_id'] for r in replacements}
    if not changed:
        return None
    parents={r['subject']:r['object'] for r in resolved.get('relations',[]) if r['predicate']=='supported_by'}
    targets={parents[o['id']] for o in resolved['objects'] if o.get('hand_geometry') in
             {'knife_edge_v1','palm_fingers_v1','human_body_v1'} and o['id'] in parents}
    named=re.search(r'/scene_\d+/([^/]+)/',text) if 'Invalid joint axis' in text else re.search(r'for obj (\S+)',text)
    affected=({named.group(1)} if named else targets)&changed
    if not affected:
        return None
    return dict(error=text[:12000],affected_object_ids=sorted(affected),
                rejected_assets={r['object_id']:r.get('selected_model_asset_ref',r['new_asset_ref'])
                                 for r in replacements if r['object_id'] in affected},
                instruction='Change only affected asset choices. Prefer another installed model with valid task support/IK/import behavior, otherwise retain that original. Preserve all scene poses, relations, human identity, and unaffected choices.')
