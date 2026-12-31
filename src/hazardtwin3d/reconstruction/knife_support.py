"""Require physical support independently of knife height relative to people."""
from .schema import SceneSpecError


def support_scene(resolved):
    parents = {r['subject']: r['object'] for r in resolved['relations']
               if r['predicate'] == 'supported_by'}
    bindings = []
    for obj in resolved['objects']:
        if obj.get('hand_geometry') == 'knife_edge_v1':
            if obj['id'] not in parents:
                raise SceneSpecError('Knife requires declared physical support: ' + obj['id'])
            bindings.append(dict(object_id=obj['id'], support_id=parents[obj['id']]))
    return {**resolved, 'falling_effects': bindings}


def validate_knife_supports(resolved):
    objects = {o['id']: o for o in resolved['objects']}
    configs = {o['name']: o for o in resolved['omnigibson_config']['objects']}
    for binding in support_scene(resolved)['falling_effects']:
        support = objects[binding['support_id']]
        names = support.get('engine_objects', [support['id']])
        if not any(not configs[name].get('visual_only', False) for name in names):
            raise SceneSpecError(f"Knife {binding['object_id']} support {support['id']} has no collision-enabled parts; "
                                 'use a physical table/counter asset, not visual-only decoration')


def knife_support_evidence(env, resolved, raytest=None):
    from .falling_support import check_falling_supports
    # Verification only: never teleport knives or change their height to pass.
    report = check_falling_supports(env, support_scene(resolved), raytest=raytest,
                                    allow_geometric_tolerance=True,extra_support_samples=True)
    report['method'] = 'declared_support_rays_with_contact_or_stable_geometry'
    return report
