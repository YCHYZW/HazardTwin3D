"""Opt-in adjacency preferences, separate from physical support relations."""
import math
from copy import deepcopy
from .geometry import _axes, _vertical_overlap, validate_resolved_geometry


def validate_layout_preferences(spec):
    preferences = spec.get('layout_preferences', [])
    ids = {obj['id'] for obj in spec['objects']}
    if not isinstance(preferences, list) or len(preferences) > 32:
        raise ValueError('layout_preferences must be a list of at most 32 entries')
    for item in preferences:
        if not isinstance(item, dict) or set(item) - {'subject','object','gap_m','max_shift_m','reason'}:
            raise ValueError('Invalid layout preference fields')
        if item.get('subject') not in ids or item.get('object') not in ids or item['subject'] == item['object']:
            raise ValueError('Layout preference requires two different existing object IDs')
        if not isinstance(item.get('reason'), str) or not item['reason'].strip():
            raise ValueError('Layout preference requires reference-based reason')
        for field, default, maximum in [('gap_m',.02,1.), ('max_shift_m',.35,.75)]:
            value = item.get(field,default)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f'layout_preferences.{field} must be finite in [0,{maximum}]')


def projected_radius(obj, axis):
    return sum(abs(sum(axis[j]*local[j] for j in (0,1)))*obj['size_m'][i]/2
               for i,local in enumerate(_axes(obj)))


def adjacency_move(a, b, gap):
    """Close the largest separating axis; require overlap along the tangent."""
    delta=[a['position_m'][i]-b['position_m'][i] for i in (0,1)]
    options=[]
    for axis in (*_axes(a), *_axes(b)):
        distance=sum(delta[i]*axis[i] for i in (0,1))
        separation=abs(distance)-projected_radius(a,axis)-projected_radius(b,axis)
        tangent=(-axis[1],axis[0])
        tangent_overlap=projected_radius(a,tangent)+projected_radius(b,tangent)-abs(sum(delta[i]*tangent[i] for i in (0,1)))
        if separation > gap+1e-6 and tangent_overlap > .02:
            amount=separation-gap
            options.append((amount,[-math.copysign(amount,distance)*axis[i] for i in (0,1)]))
    return max(options,key=lambda item:item[0]) if options else None


def repair_layout_gaps(objects, spec, catalog, robot=None):
    """Small translations only; skip unsafe preferences without failing generation."""
    from .stove_controls import compile_stove_controls, verify_knob_approach_clearance
    validate_layout_preferences(spec)
    relations=spec.get('relations',[])
    category=lambda obj:catalog[obj['asset_ref']]['category']
    adjustments, checks=[],[]
    floors=[obj for obj in objects.values() if category(obj)=='floor']
    for preference in spec.get('layout_preferences',[]):
        subject, anchor=preference['subject'],preference['object']
        check={**preference,'status':'skipped'}
        checks.append(check)
        # Architectural anchors may remain fixed; never translate a room shell.
        if category(objects[subject]) in {'floor','wall','ceiling'}:
            check['reason_skipped']='architecture is not movable';continue
        if _vertical_overlap(objects[subject],objects[anchor]) <= .02:
            check['reason_skipped']='no shared vertical span';continue
        members={subject}
        while True:
            expanded=members | {r['subject'] for r in relations if r['object'] in members}
            if members==expanded:break
            members=expanded
        if anchor in members or any(r['subject'] in members and r['object'] not in members
                                   and category(objects[r['object']]) != 'floor' for r in relations):
            check['reason_skipped']='external support or attachment would be broken';continue
        choice=adjacency_move(objects[subject],objects[anchor],preference.get('gap_m',.02))
        if choice is None:
            check.update(status='unchanged',reason_skipped='already close or no aligned adjacent faces');continue
        amount,offset=choice
        if amount > preference.get('max_shift_m',.35):
            check['reason_skipped']='required displacement exceeds local repair budget';continue
        trial=deepcopy(objects)
        for name in members:
            for i in (0,1):trial[name]['position_m'][i]+=offset[i]
        trial_robot=deepcopy(robot)
        if robot and robot.get('source_observation_id') in members:
            trial_robot['position_m']=list(trial[robot['source_observation_id']]['position_m'])
        try:
            validate_resolved_geometry(trial,relations,catalog,robot=trial_robot)
            for name in members:
                obj=trial[name]
                if floors and not any(all(abs(sum((obj['position_m'][i]-floor['position_m'][i])*axis[i] for i in (0,1)))
                                          + projected_radius(obj,axis) <= floor['size_m'][k]/2 + 1e-6
                                          for k,axis in enumerate(_axes(floor))) for floor in floors):
                    raise ValueError('would move group outside the floor')
            controls=compile_stove_controls(trial,catalog)
            verify_knob_approach_clearance({'objects':list(trial.values()),'stove_controls':controls})
            if trial_robot:
                targets=[[*obj['position_m'][:2],obj['position_m'][2]+obj['size_m'][2]/2+.08]
                         for obj in trial.values() if category(obj)=='pot']
                targets += [control['approach_target_m'] for control in controls]
                if any(math.dist(trial_robot['position_m'],target)>.75 for target in targets):
                    raise ValueError('would violate task reach radius')
        except ValueError as error:
            check['reason_skipped']=str(error);continue
        for name in sorted(members):
            objects[name]['position_m'][:]=trial[name]['position_m']
            adjustments.append({'type':'adjacency_gap','object_id':name,'translation_xy_m':offset,
                                'anchor_id':anchor,'requested_gap_m':preference.get('gap_m',.02)})
        if robot and robot.get('source_observation_id') in members:
            robot['position_m']=objects[robot['source_observation_id']]['position_m']
        check.update(status='adjusted',translation_xy_m=offset)
    return adjustments,checks
