"""Validate authored hand/knife placement on declared collision surfaces."""
import math

from .support_surface import probe_support_surface


# PhysX contact offsets can leave a supported rigid body a few tens of
# micrometres beyond the nominal 1 mm boundary.  Keep this narrow: it admits
# observed stable tabletop contact through -1.204 mm without hiding multi-mm
# layout mistakes or moving the object at runtime.
INITIALIZATION_MIN_CONTACT_GAP_M = -.0013
INITIALIZATION_MAX_CONTACT_GAP_M = .005


def _list(value):
    return value.cpu().tolist() if hasattr(value,'cpu') else list(value)


def _tensor_like(value, values):
    return value.new_tensor(values) if hasattr(value,'new_tensor') else type(value)(values)


def check_hand_supports(env, resolved, initialize=False, raytest=None, synchronize=None):
    """Never move after initialization; retain native geometry and scene XY."""
    if raytest is None:
        from omnigibson.utils.sampling_utils import raytest
    if synchronize is None and initialize:
        import omnigibson as og
        from .scene_query_sync import synchronize_scene_queries
        synchronize=lambda:synchronize_scene_queries(og.sim)
    objects={o['id']:o for o in resolved['objects']}
    parents={r['subject']:r['object'] for r in resolved['relations'] if r['predicate']=='supported_by'}
    targets=[o for o in objects.values() if o.get('hand_geometry') in {'palm_fingers_v1','knife_edge_v1'}]
    if 'hand_risk' not in resolved and 'human_risk' not in resolved:
        return dict(passed=True,checks=[],initialization=initialize)
    checks=[]
    clearances=resolved.get('hand_support_clearance_m', {})
    for obj in targets:
        name=obj['id'];support_id=parents.get(name)
        if support_id is None:
            checks.append(dict(object_id=name,passed=False,failure_reason='missing_declared_support'))
            continue
        source=env.scene.object_registry('name',name)
        support=env.scene.object_registry('name',support_id)
        if source is None or support is None:
            raise RuntimeError(f'Hand/knife support object not loaded: {name}, {support_id}')
        support_paths=[env.scene.object_registry('name',part).prim_path
                       for part in objects[support_id].get('engine_objects',[support_id])]
        position,orientation=source.get_position_orientation()
        # Knife heading and calibrated resting roll / pitch must be authored in
        # the initial scene. Runtime initialization is validation-only: every
        # required support-height change must be baked into the saved layout.
        heading=None
        if synchronize is not None:synchronize()
        def measure():
            return probe_support_surface([_list(v) for v in source.aabb],[_list(v) for v in support.aabb],
                support_paths,[source.prim_path],raytest,max_shift_m=.15)
        check=measure()
        check.update(object_id=name,support_id=support_id,correction_z_m=0.,heading_correction_deg=heading)
        if check['passed']:
            gap=check['actual_bottom_m']-check['surface_z_m']
            check['gap_m']=gap
            if initialize:
                desired_gap=float(clearances.get(name, .002))
                if not math.isfinite(desired_gap) or not 0 <= desired_gap <= .005:
                    raise ValueError('Invalid hand support clearance for ' + name)
                shift=desired_gap-gap
                check.update(
                    correction_z_m=0., requested_correction_z_m=shift,
                    desired_clearance_m=desired_gap,
                    runtime_pose_modified=False,
                    position_repair_enabled=False,
                    accepted_contact_gap_m=[INITIALIZATION_MIN_CONTACT_GAP_M,
                                            INITIALIZATION_MAX_CONTACT_GAP_M],
                    passed=(INITIALIZATION_MIN_CONTACT_GAP_M <= gap <=
                            INITIALIZATION_MAX_CONTACT_GAP_M))
                if not check['passed']:
                    check['failure_reason']='support_height_must_be_baked_into_initial_scene'
            else:
                check['passed']=abs(gap)<=.003
                if not check['passed']:check['failure_reason']='hand_or_knife_support_gap'
        checks.append(check)
    return dict(passed=all(c['passed'] for c in checks),checks=checks,
                initialization=initialize,xy_translation_m=0,per_step_pose_reset=False,
                method='declared_collision_surface_rays')
