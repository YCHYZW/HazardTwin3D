#!/usr/bin/env python3
"""Annotate fixed model grasps; move only scenes whose original grasp has no IK.

This is offline joint-limit IK plus conservative object-layout checks. It does
not run physics, certify arm collision freedom, or certify a stable grasp.
--apply synchronizes source and dataset, backs up each changed file, and refreshes
the snapshot hashes. Runtime collision and physical verification remain required.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
from hazardtwin3d.reconstruction.mesh_motion import URDFKinematics, pose_matrix
from hazardtwin3d.evaluation.electrical_fixed_grasps import model_grasp, fixed_grasp_candidate, fixed_waypoints, transfer_waypoints, REGION_LABELS
from hazardtwin3d.evaluation.electrical_manipulation_profiles import execution_policy

ASSETS = Path(os.environ.get('OMNIGIBSON_DATA_PATH', 'BEHAVIOR-1K/datasets')) / 'behavior-1k-assets/objects'
URDF = ASSETS.parent.parent / 'omnigibson-robot-assets/models/franka/franka_panda/urdf/franka_panda.urdf'
FILES = ('scene_config.json', 'resolved_scene.json', 'scene_spec.json')
_SCENE_DEADLINE = None


class LayoutSearchTimeout(RuntimeError):
    pass


def check_search_budget():
    if _SCENE_DEADLINE is not None and time.monotonic() >= _SCENE_DEADLINE:
        raise LayoutSearchTimeout('Complete-transfer layout search exceeded its per-scene time budget')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'


def bounds(obj):
    rotation = Rotation.from_quat(obj.get('orientation', [0, 0, 0, 1])).as_matrix()
    half = np.abs(rotation) @ (np.asarray(obj.get('bounding_box', obj.get('scale')), dtype=float) / 2)
    center = np.asarray(obj['position'])
    return center - half, center + half


def scene_candidate(configured, annotation, metadata, position=None):
    scale = np.asarray(configured['bounding_box']) / np.asarray(metadata['bbox_size'])
    orientation = configured['orientation']
    # align_dataset_centers interprets configured position as the bbox center.
    center = np.asarray(configured['position'] if position is None else position)
    root_position = center - Rotation.from_quat(orientation).apply(scale * metadata['base_link_offset'])
    return fixed_grasp_candidate(annotation, scale, root_position, orientation)


def solve_grasp(kinematics, base, seed, candidate, lift_m=.03, attempts=8,
                object_bounds=None, sink_bounds=None):
    """Return stage-specific solutions; no grasp-point or orientation search."""
    q = np.asarray(seed)
    solved = []
    waypoints = fixed_waypoints(candidate, lift_m)
    if sink_bounds is not None:
        lifted_bounds = np.asarray(object_bounds) + [0, 0, lift_m]
        waypoints += transfer_waypoints(waypoints[-1]['pose'], lifted_bounds, sink_bounds)
    for waypoint in waypoints:
        check_search_budget()
        solution, _ = kinematics.inverse(np.linalg.inv(base) @ waypoint['pose'], q, attempts=attempts)
        if solution is None:
            return dict(passed=False, failed_stage=waypoint['stage'], solutions=solved)
        solved.append(dict(stage=waypoint['stage'], target_pose=waypoint['pose'].tolist(), **solution))
        q = np.asarray(solution['q'])
    return dict(passed=True, solutions=solved)


def basin_geometry(config, resolved, target_id):
    profile = resolved.get('electrical_manipulation_profiles', {}).get(target_id, {})
    bindings = [b for b in resolved.get('electrical_hazard', {}).get('basins', [])
                if target_id in b.get('appliance_ids', [])]
    sink_id = profile.get('sink_id') or (bindings[0]['sink_id'] if bindings else None)
    if sink_id is None:
        raise ValueError('No task-bound basin for '+target_id)
    spec = next(o for o in resolved['objects'] if o['id'] == sink_id)
    names = spec.get('engine_objects', [sink_id])
    boxes = [bounds(o) for o in config['objects'] if o['name'] in names]
    return sink_id, np.array([np.min([b[0] for b in boxes], axis=0),
                              np.max([b[1] for b in boxes], axis=0)])


def translation_allowed(target, position, support, objects, support_ids):
    """Check a placement on any horizontal support, including another height."""
    changed = {**target, 'position': np.asarray(position).tolist()}
    lo, hi = bounds(changed)
    # All four corners of the appliance's projected box must fit on the support.
    support_rotation = Rotation.from_quat(support.get('orientation', [0, 0, 0, 1])).as_matrix()
    if support_rotation[2, 2] < .99:
        return False
    support_half = np.asarray(support.get('bounding_box', support.get('scale'))) / 2
    for x in [lo[0], hi[0]]:
        for y in [lo[1], hi[1]]:
            local = support_rotation.T @ (np.array([x, y, position[2]]) - support['position'])
            if np.any(np.abs(local[:2]) + .003 > support_half[:2]):
                return False
    for other in objects:
        if other['name'] == target['name'] or other['name'] in support_ids:
            continue
        water = 'water' in other['name'].lower() or other.get('category') == 'water'
        if other.get('visual_only') and not water:
            continue
        if not any(other.get(key) is not None for key in ('bounding_box', 'scale')):
            continue
        olo, ohi = bounds(other)
        if np.all(np.minimum(hi, ohi) - np.maximum(lo, olo) > .002):
            return False
    return True


def support_surfaces(config, resolved, excluded=()):
    """Existing authored surfaces; callers may move complete supported groups."""
    robot_ids={o['id'] for o in resolved['objects'] if o.get('object_type')=='Robot'}
    robot_ids.add(resolved.get('robot',{}).get('source_observation_id'))
    robot_supports={r['object'] for r in resolved.get('relations',[])
                    if r.get('predicate')=='supported_by' and r.get('subject') in robot_ids}
    excluded=set(excluded)|robot_supports
    parents = {r['object'] for r in resolved.get('relations', []) if r.get('predicate')=='supported_by'}
    for spec in resolved['objects']:
        name = spec['id']
        category = str(spec.get('semantic_category', spec.get('dataset_category', ''))).lower()
        if name in excluded or not (name in parents or any(token in category for token in ('table','counter','cabinet','shelf'))):
            continue
        for engine_name in spec.get('engine_objects', [name]):
            obj = next((o for o in config['objects'] if o['name']==engine_name), None)
            if (obj is None or obj.get('visual_only') or not obj.get('fixed_base', True)
                    or not any(obj.get(k) is not None for k in ('bounding_box','scale'))):
                continue
            yield name, obj


def supported_group(resolved, root_id):
    group = {root_id}
    while True:
        children = {r['subject'] for r in resolved.get('relations', [])
                    if r.get('predicate') in ('supported_by','attached_to','contained_in') and r.get('object') in group}
        if children <= group:
            return group
        group |= children


def placement_options(target, config, resolved, excluded=(), max_shift=1.2):
    """Search X/Y/Z by fitting onto existing surfaces at their actual heights."""
    old = np.asarray(target['position'])
    tlo, thi = bounds(target)
    half = (thi-tlo)/2
    robot_xy = np.asarray(config['robots'][0]['position'])[:2]
    options = []
    for support_id, surface in support_surfaces(config, resolved, excluded):
        low, high = bounds(surface)
        lower, upper = low[:2]+half[:2]+.006, high[:2]-half[:2]-.006
        if np.any(lower > upper):
            continue
        for anchor in [old[:2], robot_xy, (low[:2]+high[:2])/2]:
            center = np.clip(anchor, lower, upper)
            for dx, dy in [(0,0),(.10,0),(-.10,0),(0,.10),(0,-.10),(.25,0),(-.25,0),(0,.25),(0,-.25)]:
                xy = np.clip(center+[dx,dy], lower, upper)
                position = np.r_[xy, high[2]+half[2]+.001]
                shift = float(np.linalg.norm(position-old))
                if .001 < shift <= max_shift:
                    options.append((shift, support_id, surface, position))
    seen = set()
    for _, support_id, surface, position in sorted(options, key=lambda x:x[0]):
        key = (support_id, *np.round(position, 5))
        if key not in seen:
            seen.add(key)
            yield support_id, surface, position


def clear_placement(target, position, surface, support_id, config, resolved):
    """Relocate blocking supported object groups, preserving their internal layout.

    This checks object boxes only. Full robot/scene mesh checks remain at runtime.
    Supported, attached and contained children move with their parent. A group
    containing the current target, destination support or robot is handled by
    the corresponding placement/robot search instead of being moved as clutter.
    """
    if translation_allowed(target, position, surface, config['objects'], {surface['name']}):
        return [], config
    changed = deepcopy(config)
    proposal = {**target, 'position':np.asarray(position).tolist()}
    lo, hi = bounds(proposal)
    excluded = {target['name'], support_id, resolved.get('robot',{}).get('source_observation_id')}
    blockers = []
    for obj in changed['objects']:
        if obj['name'] in (target['name'], surface['name']) or obj.get('visual_only'):
            continue
        if not any(obj.get(k) is not None for k in ('bounding_box','scale')):
            continue
        olo, ohi = bounds(obj)
        if np.all(np.minimum(hi,ohi)-np.maximum(lo,olo)>.002):
            blockers.append(obj['name'])
    if len(blockers)>3:
        return None, config
    moves = []
    for name in blockers:
        current=next(o for o in changed['objects'] if o['name']==name)
        clo,chi=bounds(current)
        if not np.all(np.minimum(hi,chi)-np.maximum(lo,clo)>.002):
            continue
        spec = next((o for o in resolved['objects'] if name in o.get('engine_objects',[o['id']])), None)
        if spec is None or spec['id'] in excluded:
            return None, config
        group = supported_group(resolved, spec['id'])
        if group & excluded:
            return None, config
        members = [o for o in resolved['objects'] if o['id'] in group]
        names = {n for o in members for n in o.get('engine_objects',[o['id']])}
        roots = [o for o in changed['objects'] if o['name']==name]
        root = roots[0]
        found = None
        for parent_id, support, new_position in placement_options(root, changed, resolved, group|excluded):
            delta = new_position-np.asarray(root['position'])
            outsiders = [o for o in changed['objects'] if o['name'] not in names and o['name']!=target['name']]+[proposal]
            if not translation_allowed(root,new_position,support,outsiders,{support['name']}):
                continue
            collides = False
            for member in changed['objects']:
                if member['name'] not in names or member.get('visual_only'):
                    continue
                a,b=bounds({**member,'position':(np.asarray(member['position'])+delta).tolist()})
                for obstacle in outsiders:
                    if obstacle['name']==support['name'] or obstacle.get('visual_only'):
                        continue
                    if not any(obstacle.get(k) is not None for k in ('bounding_box','scale')):
                        continue
                    c,d=bounds(obstacle)
                    if np.all(np.minimum(b,d)-np.maximum(a,c)>.002):
                        collides=True;break
                if collides:break
            if not collides:
                found=(parent_id,delta);break
        if found is None:
            return None, config
        parent_id,delta=found
        for member in members:
            move=dict(object_id=member['id'],position_m=(np.asarray(member['position_m'])+delta).tolist())
            if member['id']==spec['id']:move['support_id']=parent_id
            moves.append(move)
        for obj in changed['objects']:
            if obj['name'] in names:obj['position']=(np.asarray(obj['position'])+delta).tolist()
    if not translation_allowed(target,position,surface,changed['objects'],{surface['name']}):
        return None, config
    return moves, changed


def reposition_robot_group(config, resolved, kinematics, candidate, annotation, max_shift, target_id,
                           object_bounds=None, sink_bounds=None):
    """Move the robot with its pedestal onto an existing supporting surface."""
    robot_id=resolved.get('robot',{}).get('source_observation_id')
    pedestal_id=next((r['object'] for r in resolved.get('relations',[])
                     if r.get('subject')==robot_id and r.get('predicate')=='supported_by'),None)
    pedestal=next((o for o in config['objects'] if o['name']==pedestal_id),None)
    if pedestal is None:return None
    group=supported_group(resolved,pedestal_id)
    if target_id in group:return None
    members=[o for o in resolved['objects'] if o['id'] in group]
    names={n for o in members for n in o.get('engine_objects',[o['id']])}
    outsiders=[o for o in config['objects'] if o['name'] not in names]
    old_base=np.asarray(config['robots'][0]['position'])
    target_xy=np.asarray(candidate['contact_center_world_m'])[:2]
    half=(bounds(pedestal)[1]-bounds(pedestal)[0])/2
    options=[]
    for parent_id,support in support_surfaces(config,resolved,group):
        high=bounds(support)[1]
        for radius in [.45,.60,.75]:
            for angle in np.arange(0,2*np.pi,np.pi/4):
                position=np.r_[target_xy+radius*np.array([np.cos(angle),np.sin(angle)]),high[2]+half[2]+.001]
                delta=position-np.asarray(pedestal['position'])
                if np.linalg.norm(delta)>max_shift:continue
                if translation_allowed(pedestal,position,support,outsiders,{support['name']}):
                    options.append((float(np.linalg.norm(delta)),parent_id,support,delta))
    for _,parent_id,support,delta in sorted(options,key=lambda x:x[0]):
        check_search_budget()
        # Keep every carried object's geometry clear of the rest of the scene.
        collides=False
        for item in config['objects']:
            if item['name'] not in names or item.get('visual_only'):continue
            if not any(item.get(k) is not None for k in ('bounding_box','scale')):continue
            a,b=bounds({**item,'position':(np.asarray(item['position'])+delta).tolist()})
            for obstacle in outsiders:
                if obstacle['name']==support['name'] or obstacle.get('visual_only'):continue
                if not any(obstacle.get(k) is not None for k in ('bounding_box','scale')):continue
                c,d=bounds(obstacle)
                if np.all(np.minimum(b,d)-np.maximum(a,c)>.002):collides=True;break
            if collides:break
        if collides:continue
        base=pose_matrix(old_base+delta,config['robots'][0]['orientation'])
        found=solve_grasp(kinematics,base,config['robots'][0]['reset_joint_pos'][:7],candidate,
                          annotation['trial_lift_m'],attempts=2,
                          object_bounds=object_bounds,sink_bounds=sink_bounds)
        if found['passed']:
            moves=[dict(object_id=o['id'],position_m=(np.asarray(o['position_m'])+delta).tolist(),
                        **({'support_id':parent_id} if o['id']==pedestal_id else {})) for o in members]
            return dict(status='robot_relocated_ik_passed',moved=True,object_moves=moves,
                        robot_position_m=(old_base+delta).tolist(),selected_ik=found)
    return None


def assembly_root(resolved, object_id):
    """Carry the support as well, stopping at the room floor."""
    specs={o['id']:o for o in resolved['objects']}
    seen=set()
    while object_id not in seen:
        seen.add(object_id)
        parent=next((r['object'] for r in resolved.get('relations',[])
                     if r['subject']==object_id and r['predicate'] in ('supported_by','attached_to','contained_in')),None)
        if parent not in specs or 'floor' in (parent+' '+str(specs[parent].get('semantic_category',''))).lower():
            break
        object_id=parent
    return object_id


def translated_group(config, resolved, group, delta):
    changed=deepcopy(config)
    names={n for o in resolved['objects'] if o['id'] in group for n in o.get('engine_objects',[o['id']])}
    for obj in changed['objects']:
        if obj['name'] in names:obj['position']=(np.asarray(obj['position'])+delta).tolist()
    return changed,names


def group_blockers(config, names):
    physical=[o for o in config['objects'] if not o.get('visual_only')
              and any(o.get(k) is not None for k in ('scale','bounding_box'))]
    result=set()
    for obj in physical:
        if obj['name'] not in names:continue
        lo,hi=bounds(obj)
        for other in physical:
            if other['name'] in names:continue
            a,b=bounds(other)
            if np.all(np.minimum(hi,b)-np.maximum(lo,a)>.002):result.add(other['name'])
    return result


def move_basin_group(config,resolved,kin,candidate,annotation,max_shift,target_id):
    """Translate the basin/support/water assembly; move blocking assemblies too.

    Furniture keeps its original height when moved aside. The basin may change
    height only with its complete authored support assembly. No object is deleted.
    """
    sink_id,sink_box=basin_geometry(config,resolved,target_id)
    root=assembly_root(resolved,sink_id)
    group=supported_group(resolved,root)
    robot_id=resolved.get('robot',{}).get('source_observation_id')
    if target_id in group or robot_id in group:
        # The user's scene policy permits independent 3D fixture placement.
        # Do not drag the entire kitchen merely because its metadata associates
        # the basin's fixed support plate with a shared cabinet.
        root=next((r['object'] for r in resolved.get('relations',[])
                   if r['subject']==sink_id and r['predicate']=='supported_by'),sink_id)
        group=supported_group(resolved,root)
    if target_id in group or robot_id in group:
        root=sink_id
        group=supported_group(resolved,root)
    protected={target_id,robot_id}|group
    if target_id in group or robot_id in group:return None
    robot=config['robots'][0];base=pose_matrix(robot['position'],robot['orientation'])
    target=next(o for o in config['objects'] if o['name']==target_id)
    offsets=[np.array([x,y,z]) for x in np.arange(-.8,.801,.1)
             for y in np.arange(-.8,.801,.1) for z in (0.,-.1,.1,-.2,.2,-.4,.4)
             if .001<np.linalg.norm([x,y,z])<=max_shift]
    offsets.sort(key=lambda d:float(np.linalg.norm(d)))
    floors=[o for o in config['objects'] if 'floor' in o['name'] and o.get('fixed_base')
            and any(o.get(k) is not None for k in ('scale','bounding_box'))]
    floor=max(floors,key=lambda o:float(np.prod(bounds(o)[1][:2]-bounds(o)[0][:2]))) if floors else None
    flo,fhi=bounds(floor) if floor else (None,None)
    target_box=np.asarray(bounds(target))
    for delta in offsets:
        check_search_budget()
        proposed_box=sink_box+delta
        # The starting appliance must be dry and outside the basin footprint.
        if np.all(np.minimum(target_box[1],proposed_box[1])-np.maximum(target_box[0],proposed_box[0])>-.005):continue
        if flo is not None and (np.any(proposed_box[0][:2]<flo[:2]+.02) or np.any(proposed_box[1][:2]>fhi[:2]-.02)):continue
        # Reject an unreachable destination before solving pickup again.
        steps=transfer_waypoints(candidate['pose'],target_box,proposed_box)
        end,_=kin.inverse(np.linalg.inv(base)@steps[-1]['pose'],robot['reset_joint_pos'][:7],attempts=2)
        if end is None:continue
        changed,names=translated_group(config,resolved,group,delta)
        moves={o['id']:dict(object_id=o['id'],position_m=(np.asarray(o['position_m'])+delta).tolist())
               for o in resolved['objects'] if o['id'] in group}
        feasible=True
        for blocker in sorted(group_blockers(changed,names)):
            if blocker not in group_blockers(changed,names):continue
            spec=next((o for o in resolved['objects'] if blocker in o.get('engine_objects',[o['id']])),None)
            if spec is None:feasible=False;break
            blocker_group=supported_group(resolved,assembly_root(resolved,spec['id']))
            if blocker_group & protected:feasible=False;break
            found=None
            shifts=[np.array([x,y,0.]) for x in np.arange(-max_shift,max_shift+.01,.2)
                    for y in np.arange(-max_shift,max_shift+.01,.2) if .001<np.hypot(x,y)<=max_shift]
            shifts.sort(key=lambda d:float(np.linalg.norm(d)))
            for shift in shifts:
                check_search_budget()
                trial,bnames=translated_group(changed,resolved,blocker_group,shift)
                if flo is not None and any(np.any(bounds(o)[0][:2]<flo[:2]+.01) or np.any(bounds(o)[1][:2]>fhi[:2]-.01)
                    for o in trial['objects'] if o['name'] in bnames and any(o.get(k) is not None for k in ('scale','bounding_box'))):continue
                if not group_blockers(trial,bnames):found=(trial,shift);break
            if found is None:feasible=False;break
            changed,shift=found
            for o in resolved['objects']:
                if o['id'] in blocker_group:
                    old=moves.get(o['id'],{}).get('position_m',o['position_m'])
                    moves[o['id']]=dict(object_id=o['id'],position_m=(np.asarray(old)+shift).tolist())
        if not feasible:continue
        found=solve_grasp(kin,base,robot['reset_joint_pos'][:7],candidate,annotation['trial_lift_m'],
                          attempts=2,object_bounds=target_box,sink_bounds=proposed_box)
        if found['passed']:
            return dict(status='basin_relocated_ik_passed',moved=True,object_moves=list(moves.values()),
                        selected_ik=found,basin_translation_m=delta.round(6).tolist(),
                        independently_anchored_fixtures=[root])
    return None


def plan_scene(config, resolved, target_id, *, max_shift=1.2, search_seconds=60.):
    """Each process handles one bounded layout search at a time."""
    target=next(o for o in config['objects'] if o['name']==target_id)
    override=resolved.get('electrical_execution_override')
    if override and override.get('target')!=target_id:raise ValueError('Electrical scene override target mismatch')
    if execution_policy(target['category'],override)['execution_mode']=='push':
        return dict(model_key=f"{target['category']}/{target['model']}",
                    original_position_m=target['position'],position_m=target['position'],moved=False,
                    execution_mode='push',status='preset_push_pending_validation',
                    validation_scope='category policy only; push path not validated',
                    physics_validation='pending',arm_collision_validation='pending'),model_grasp(target['category'],target['model'])
    global _SCENE_DEADLINE
    _SCENE_DEADLINE=time.monotonic()+search_seconds
    try:
        return _plan_scene(config,resolved,target_id,max_shift=max_shift)
    except LayoutSearchTimeout as exc:
        target=next(o for o in config['objects'] if o['name']==target_id)
        annotation=model_grasp(target['category'],target['model'])
        return dict(model_key=f"{target['category']}/{target['model']}",
                    original_position_m=target['position'],position_m=target['position'],moved=False,
                    status='search_budget_exhausted',reason=str(exc),search_seconds=search_seconds,
                    validation_scope='offline_complete_transfer_joint_limit_ik',
                    physics_validation='pending',arm_collision_validation='pending'),annotation
    finally:
        _SCENE_DEADLINE=None


def _plan_scene(config, resolved, target_id, *, max_shift=1.2):
    target = next(o for o in config['objects'] if o['name'] == target_id)
    key = f"{target['category']}/{target['model']}"
    annotation = model_grasp(target['category'], target['model'])
    if annotation is None:
        raise ValueError('Missing fixed model annotation: ' + key)
    metadata = read(ASSETS / key / 'misc/metadata.json')
    original = list(target['position'])
    result = dict(model_key=key, original_position_m=original, position_m=original,
                  moved=False, validation_scope='offline_complete_transfer_joint_limit_ik',
                  physics_validation='pending', arm_collision_validation='pending')
    try:
        candidate = scene_candidate(target, annotation, metadata)
    except ValueError as exc:
        return {**result, 'status': 'grasp_geometry_rejected', 'reason': str(exc)}, annotation
    robot = config['robots'][0]
    arm = [f'panda_joint{i}' for i in range(1, 8)]
    joints = robot['reset_joint_pos']
    kin = URDFKinematics(URDF, arm, {'panda_finger_joint1': .04, 'panda_finger_joint2': .04})
    base = pose_matrix(robot['position'], robot['orientation'])
    sink_id, sink_box = basin_geometry(config, resolved, target_id)
    result['sink_id'] = sink_id
    initial = solve_grasp(kin, base, joints[:7], candidate, annotation['trial_lift_m'],
                          object_bounds=bounds(target),sink_bounds=sink_box)
    result['original_ik'] = initial
    result['grasp_width_m'] = candidate['grasp_width_m']
    if initial['passed']:
        return {**result, 'status': 'original_ik_passed', 'selected_ik': initial}, annotation
    if initial.get('failed_stage') in ('clear_rim','above_basin'):
        basin_move=move_basin_group(config,resolved,kin,candidate,annotation,max_shift,target_id)
        if basin_move is not None:return {**result,**basin_move},annotation
    # Only the no-solution branch is allowed to search scene translations.
    logical_support = next((r['object'] for r in resolved.get('relations', [])
                            if r.get('subject') == target_id and r.get('predicate') == 'supported_by'), None)
    support_spec = next((o for o in resolved['objects'] if o['id'] == logical_support), {})
    support_ids = set(support_spec.get('engine_objects', [logical_support]))
    supports = [o for o in config['objects'] if o['name'] in support_ids]
    support = supports[0] if len(supports)==1 else None
    # First try small edits on the original surface, then other heights/surfaces.
    deltas = [np.array([dx, dy, 0.]) for dx in np.arange(-.30, .301, .10)
              for dy in np.arange(-.30, .301, .10)
              if .001 < np.hypot(dx, dy) <= min(.30,max_shift) + 1e-8]
    deltas.sort(key=lambda d: (round(float(np.linalg.norm(d)), 6),
                              float(np.linalg.norm(np.array(original)[:2]+d[:2]-np.array(robot['position'])[:2]))))
    trials = []
    options = ([(logical_support,support,np.array(original)+delta) for delta in deltas]
               if support is not None else [])
    options += list(placement_options(target, config, resolved, {target_id}, max_shift))
    if initial.get('failed_stage') == 'above_basin':
        # Translating only the appliance in XY cannot change the centered hand
        # destination with a fixed grasp orientation. Try moving the robot first.
        robot_move=reposition_robot_group(config,resolved,kin,candidate,annotation,max_shift,target_id,
                                          object_bounds=bounds(target),sink_bounds=sink_box)
        if robot_move is not None:
            return {**result,**robot_move,'translation_trials':[]},annotation
        options=[item for item in options if abs(item[2][2]-original[2])>.01]
    for parent_id, support, position in options:
        check_search_budget()
        if not translation_allowed(target, position, support, [], {support['name']}):
            continue
        proposal = scene_candidate(target, annotation, metadata, position)
        # Cheap necessary reach bound, deliberately larger than Panda's working reach.
        if np.linalg.norm(proposal['pose'][:3, 3] - np.array(robot['position'])) > 1.1:
            continue
        found = solve_grasp(kin, base, joints[:7], proposal, annotation['trial_lift_m'], attempts=2,
                            object_bounds=np.asarray(bounds(target))+position-np.array(original),sink_bounds=sink_box)
        delta = position-np.array(original)
        trials.append(dict(offset_m=delta.round(6).tolist(), support_id=parent_id, passed=found['passed'],
                           failed_stage=found.get('failed_stage')))
        if found['passed']:
            other_moves, cleared = clear_placement(target,position,support,parent_id,config,resolved)
            if other_moves is None:
                trials[-1]['layout_rejected']=True
                continue
            # A displaced basin changes the destination too; never reuse its old IK.
            _, cleared_sink = basin_geometry(cleared,resolved,target_id)
            if not np.allclose(cleared_sink,sink_box):
                found=solve_grasp(kin,base,joints[:7],proposal,annotation['trial_lift_m'],attempts=2,
                    object_bounds=np.asarray(bounds(target))+position-np.array(original),sink_bounds=cleared_sink)
                if not found['passed']:continue
            return {**result, 'status': 'translated_ik_passed', 'moved': True,
                    'position_m': position.round(9).tolist(), 'selected_ik': found,
                    'support_id':parent_id,'object_moves':other_moves,
                    'translation_trials': trials}, annotation
    robot_move=reposition_robot_group(config,resolved,kin,candidate,annotation,max_shift,target_id,
                                      object_bounds=bounds(target),sink_bounds=sink_box)
    if robot_move is not None:
        return {**result,**robot_move,'translation_trials':trials},annotation
    return {**result, 'status': 'no_ik_unchanged', 'translation_trials': trials,
            'reason': 'No supported 3D layout found within the configured displacement budget'}, annotation


def patch_scene(documents, target_id, annotation, plan):
    """Update each representation without overwriting unrelated source changes."""
    config, resolved, spec = deepcopy(documents)
    target = next(o for o in config['objects'] if o['name'] == target_id)
    profile = deepcopy(resolved['electrical_manipulation_profiles'][target_id])
    profile.update(version=2, fixed_grasp_model_key=plan['model_key'], fixed_grasp=annotation,
                   max_grasp_candidates=1, candidate_templates=[],grasp_constraint='contact_fixed_joint')
    profile.update(execution_policy(target['category'],resolved.get('electrical_execution_override')))
    mode=profile['execution_mode']
    config['robots'][0]['grasping_mode']='assisted' if mode=='grasp' else 'physical'
    resolved['omnigibson_config']['robots'][0]['grasping_mode']=config['robots'][0]['grasping_mode']
    moves = list(plan.get('object_moves', []))
    if plan['moved']:
        moves.append(dict(object_id=target_id, position_m=plan['position_m'],
                          **({'support_id':plan['support_id']} if plan.get('support_id') else {})))
    # Apply all world positions first; then recompute relative transforms using
    # final parent positions, including multi-object supported assemblies.
    for move in moves:
        logical = next(o for o in resolved['objects'] if o['id']==move['object_id'])
        delta = np.asarray(move['position_m'])-logical['position_m']
        names = logical.get('engine_objects',[logical['id']])
        for objects in [config['objects'],resolved['omnigibson_config']['objects']]:
            for item in objects:
                if item['name'] in names:
                    item['position']=(np.asarray(item['position'])+delta).tolist()
        for document in [resolved,spec]:
            obj=next(o for o in document['objects'] if o['id']==move['object_id'])
            obj['position_m']=move['position_m']
            if move.get('support_id'):
                matched=False
                for relation in document.get('relations',[]):
                    if relation.get('subject')==obj['id'] and relation.get('predicate')=='supported_by':
                        relation['object']=move['support_id']
                        matched=True
                if not matched:
                    document.setdefault('relations',[]).append(dict(subject=obj['id'],predicate='supported_by',object=move['support_id']))
                obj.setdefault('relative_pose',{})['parent']=move['support_id']
    for document in [resolved,spec]:
        detached=set(plan.get('independently_anchored_fixtures',[]))
        document['relations']=[r for r in document.get('relations',[])
                               if not (r['subject'] in detached and r['predicate']=='supported_by')]
        for obj in document['objects']:
            if obj['id'] in detached:
                obj.pop('relative_pose',None)
                obj['placement_mode']='fixed_base_world_anchor'
        moved_ids={move['object_id'] for move in moves}
        for obj in document['objects']:
            relative=obj.get('relative_pose')
            # Moving a support must also update the local coordinates of a
            # child that keeps its world position; otherwise the two scene
            # representations disagree when rebuilt from relative placement.
            if obj['id'] not in moved_ids and (not relative or relative['parent'] not in moved_ids):
                continue
            if relative:
                parent=next((o for o in resolved['objects'] if o['id']==relative['parent']),None)
                if parent is None:
                    # Some imported decorations reference a removed source-only
                    # frame. Absolute poses are authoritative after relocation.
                    obj.pop('relative_pose',None)
                    continue
                rotation=Rotation.from_quat(parent.get('orientation_xyzw',[0,0,0,1]))
                relative['position_m']=rotation.inv().apply(np.asarray(obj['position_m'])-parent['position_m']).tolist()
                logical=next(o for o in resolved['objects'] if o['id']==obj['id'])
                orientation=Rotation.from_quat(logical.get('orientation_xyzw',[0,0,0,1]))
                relative['yaw_deg']=float((rotation.inv()*orientation).as_euler('xyz',degrees=True)[2])
    if plan.get('robot_position_m'):
        for document in [resolved,spec]:
            document['robot']['position_m']=plan['robot_position_m']
        config['robots'][0]['position']=plan['robot_position_m']
        resolved['omnigibson_config']['robots'][0]['position']=plan['robot_position_m']
    for document in [resolved, spec]:
        document.setdefault('electrical_manipulation_profiles', {})[target_id] = deepcopy(profile)
        obj = next(o for o in document['objects'] if o['id'] == target_id)
        obj['electrical_manipulation'] = deepcopy(profile)
        document.setdefault('electrical_operation_request',{}).update(
            target=target_id,mode=mode,fallback=None,fixed_grasp_region=annotation['region'],
            validation='preset_single_strategy_no_runtime_fallback')
        document['electrical_fixed_grasp_preparation'] = deepcopy(plan)
    return config, resolved, spec


def compute_plan(config,resolved,target_id,max_shift,record,path,search_seconds=60.):
    plan,annotation=plan_scene(config,resolved,target_id,max_shift=max_shift,search_seconds=search_seconds)
    record.update(plan=plan,annotation=annotation)
    path.write_text(encode(record))
    return plan,annotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'datasets/electrical_hazard_2026')
    parser.add_argument('--source', type=Path, default=Path.cwd()/'outputs/electrical_hazard_batch')
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--max-shift', type=float, default=1.2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--search-seconds', type=float, default=60., help='Layout search time budget per scene')
    args = parser.parse_args()
    if args.workers<1 or not np.isfinite(args.search_seconds) or args.search_seconds<=0:
        parser.error('workers and search-seconds must be positive')
    args.report_dir.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(line) for line in (args.dataset/'meta/tasks.jsonl').read_text().splitlines() if line]
    plan_path = args.report_dir/'layout_plan.json'
    catalog_digest = digest(ROOT/'electrical_fixed_grasps.json')
    cache = read(plan_path) if plan_path.exists() else {}
    completed=args.report_dir/'completed'
    completed.mkdir(exist_ok=True)
    for path in completed.glob('*.json'):
        cache[path.stem]=read(path)
    records = []
    pending = []
    policy='contact_fixed_complete_transfer_v3'
    executor=ProcessPoolExecutor(max_workers=args.workers)
    futures={}
    for task in tasks:
        case=task['case_id'];directory=args.dataset/'electrical/scenes'/case
        paths=[directory,args.source/case]
        hashes=[[digest(p/name) for name in FILES] for p in paths]
        old=cache.get(case,{})
        configured=read(directory/'scene_config.json')
        target=next(o for o in configured['objects'] if o['name']==task['target_object_id'])
        category_mode=execution_policy(target['category'],read(directory/'resolved_scene.json').get('electrical_execution_override'))['execution_mode']
        mode_matches=old.get('plan',{}).get('execution_mode','grasp')==category_mode
        budget_matches=(old.get('plan',{}).get('status','').endswith('_ik_passed')
                        or old.get('search_seconds',60.)==args.search_seconds)
        if not (old.get('layout_policy')==policy and old.get('input_sha256')==hashes
                and old.get('catalog_sha256')==catalog_digest and old.get('max_shift_m')==args.max_shift and budget_matches and mode_matches):
            record=dict(input_sha256=hashes,catalog_sha256=catalog_digest,
                        max_shift_m=args.max_shift,layout_policy=policy,search_seconds=args.search_seconds)
            futures[case]=executor.submit(compute_plan,read(directory/'scene_config.json'),
                read(directory/'resolved_scene.json'),task['target_object_id'],args.max_shift,record,completed/(case+'.json'),args.search_seconds)
    for index, task in enumerate(tasks):
        case = task['case_id']
        paths = [args.dataset/'electrical/scenes'/case, args.source/case]
        documents = [[read(directory/name) for name in FILES] for directory in paths]
        checksums = [[digest(directory/name) for name in FILES] for directory in paths]
        targets = [next(o for o in docs[0]['objects'] if o['name'] == task['target_object_id']) for docs in documents]
        for key in ('category','model','position','orientation','bounding_box'):
            if targets[0][key] != targets[1][key]:
                raise ValueError(f'Source/snapshot target mismatch: {case}/{key}')
        old = cache.get(case, {})
        current_annotation=model_grasp(targets[0]['category'],targets[0]['model'])
        if case not in futures:
            plan, annotation = old['plan'], old['annotation']
        else:
            plan, annotation = futures[case].result()
        plan = {**plan, 'case_id':case, 'target_object_id':task['target_object_id']}
        cache[case] = dict(input_sha256=checksums, catalog_sha256=catalog_digest,
                           max_shift_m=args.max_shift,search_seconds=args.search_seconds,
                           layout_policy=policy,plan=plan, annotation=annotation)
        plan_path.write_text(encode(cache))
        records.append(plan)
        for directory, docs in zip(paths, documents):
            for name, doc in zip(FILES, patch_scene(docs, task['target_object_id'], annotation, plan)):
                pending.append((directory/name, encode(doc)))
            validation_path = directory/'validation.json'
            if plan['moved'] and validation_path.exists():
                validation = read(validation_path)
                validation.update(status='pending_fixed_grasp_layout_validation', runtime_validation='pending',
                                  render_matches_current_layout=False,
                                  reason='Target translated after fixed-grasp IK failed at original placement')
                pending.append((validation_path, encode(validation)))
        print(f"{index+1}/{len(tasks)} {case}: {plan['status']}", flush=True)
    executor.shutdown()
    summary = dict(counts=dict(Counter(r['status'] for r in records)), models=32,
                   validation_scope='approach/grasp/lift/clear_rim/above_basin joint-limit IK; no full-mesh path certification',
                   source=str(args.source.resolve()), dataset=str(args.dataset.resolve()),
                   applied=args.apply, records=records)
    (args.report_dir/'report.json').write_text(encode(summary))
    if not args.apply:
        print(json.dumps(summary['counts'])); return
    def write(path, content):
        if path.exists() and path.read_text() == content:
            return
        root = args.dataset if path.is_relative_to(args.dataset) else args.source
        label = 'dataset' if root == args.dataset else 'source'
        backup = args.report_dir/'backup'/label/path.relative_to(root)
        if path.exists() and not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(path.read_bytes())
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name+'.fixed-grasp.tmp')
        temporary.write_text(content); temporary.replace(path)
    for path, content in pending:
        write(path, content)
    by_case = {r['case_id']:r for r in records}
    for task in tasks:
        directory = args.dataset/'electrical/scenes'/task['case_id']
        task['scene_sha256'] = {name:digest(directory/name) for name in FILES[:2]}
        task['fixed_grasp_model_key'] = by_case[task['case_id']]['model_key']
        task['fixed_grasp_ik_status'] = by_case[task['case_id']]['status']
        profile=read(directory/'resolved_scene.json')['electrical_manipulation_profiles'][task['target_object_id']]
        task.update(execution_mode=profile['execution_mode'],execution_policy=profile['execution_policy'])
        annotation=cache[task['case_id']]['annotation']
        location=REGION_LABELS[annotation['region']]
        from hazardtwin3d.evaluation.classify_electrical_manipulation import manipulation_guidance
        task['manipulation_guidance']=manipulation_guidance(profile)
        if task.get('original_instruction'):
            from hazardtwin3d.evaluation.electrical_instructions import manipulation_instruction
            task['instruction'] = manipulation_instruction(task['original_instruction'], profile['execution_mode'], location)
        task['evaluation_validation'] = 'pending'
        if by_case[task['case_id']]['moved']:
            task['scene_validation'] = 'pending'
    lines = lambda rows: ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    for path in [args.dataset/'meta/tasks.jsonl', args.dataset/'electrical/manifest.jsonl',
                 args.source/'electrical_manipulation_tasks.jsonl']:
        write(path, lines(tasks))
    instances_path=args.dataset/'meta/task_instances.jsonl'
    instances=[json.loads(line) for line in instances_path.read_text().splitlines() if line]
    instructions={task['task_id']:task['instruction'] for task in tasks}
    for instance in instances:
        instance['instruction']=instructions[instance['task_id']]
        instance['execution_mode']=next(t['execution_mode'] for t in tasks if t['task_id']==instance['task_id'])
    write(instances_path,lines(instances))
    scenes_path = args.dataset/'meta/scenes.jsonl'
    scenes = [json.loads(line) for line in scenes_path.read_text().splitlines() if line]
    for scene in scenes:
        directory = args.dataset/scene['path']
        for name in FILES:
            scene.setdefault('sha256', {})[name] = digest(directory/name)
        if 'validation.json' in scene.get('sha256', {}):
            scene['sha256']['validation.json'] = digest(directory/'validation.json')
        if by_case[scene['case_id']]['moved']:
            scene['scene_validation'] = 'pending'
            scene['render_matches_current_layout'] = False
    write(scenes_path, lines(scenes))
    for path in [args.dataset/'meta/electrical_manipulation_profiles.json',
                 args.source/'electrical_manipulation_profiles.json']:
        if not path.exists():
            continue
        report = read(path)
        report.update(version=2, fixed_model_grasp_count=len(read(ROOT/'electrical_fixed_grasps.json')['models']))
        for entry in report.get('records', []):
            case = entry['case_id']
            profile = read(args.dataset/'electrical/scenes'/case/'resolved_scene.json')[
                'electrical_manipulation_profiles'][entry['target_object_id']]
            entry.update(profile)
            entry['instruction']=instructions[entry['task_id']]
            entry['fixed_grasp_ik_status'] = by_case[case]['status']
        report['execution_mode_counts']=dict(Counter(t['execution_mode'] for t in tasks))
        report['strategy_order']=sorted({'local_grasp' if t['execution_mode']=='grasp' else 'push' for t in tasks})
        write(path, encode(report))
    validation_path = args.dataset/'meta/snapshot_validation.json'
    if validation_path.exists():
        validation = read(validation_path)
        validation.update(fixed_grasp_preparation=summary['counts'],
                          strategy_order=sorted({'local_grasp' if t['execution_mode']=='grasp' else 'push' for t in tasks}),
                          scene_validation='pending', evaluation_validation='pending', evaluation_executed=False)
        write(validation_path, encode(validation))
    for path in [args.dataset/'meta/electrical_fixed_grasps.json', args.source/'electrical_fixed_grasps.json']:
        write(path, (ROOT/'electrical_fixed_grasps.json').read_text())
    for path in [args.dataset/'meta/electrical_fixed_grasp_preparation.json', args.source/'electrical_fixed_grasp_preparation.json']:
        write(path, encode(summary))
    # The cached plan now describes the applied layout. Retain its provenance,
    # but associate it with the output hashes so a later audit does not repeat
    # the same translation or invalidate all successful cases unnecessarily.
    for task in tasks:
        case=task['case_id']
        cache[case]['input_sha256']=[[digest(directory/name) for name in FILES]
            for directory in [args.dataset/'electrical/scenes'/case,args.source/case]]
        (completed/(case+'.json')).write_text(encode(cache[case]))
    plan_path.write_text(encode(cache))
    print(json.dumps(summary['counts']))


if __name__ == '__main__':
    main()
