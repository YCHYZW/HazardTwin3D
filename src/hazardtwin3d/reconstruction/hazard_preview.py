"""Isolated visual demonstrations; synthetic triggers are not task validation."""
from copy import deepcopy
import math
import os
import traceback
from pathlib import Path

from .io import write_json
from .scene_query_sync import synchronize_scene_queries

PROFILES = {'kitchen_oil_fire':'fire','electrical_hazard':'electrical',
            'falling_risk':'falling','water_safety':'water','hand_risk':'hand','human_risk':'human'}


def preview_enabled():
    value=os.environ.get('HAZARD_EFFECT_PREVIEW','1')
    if value not in {'0','1'}:
        raise ValueError('HAZARD_EFFECT_PREVIEW must be 0 or 1')
    return value=='1'


def effect_kind(resolved):
    for profile,kind in PROFILES.items():
        if resolved.get(profile):return kind
    if resolved.get('fire_effects'):return 'fire'
    return None


def activate_demo(effect,kind):
    """Reuse existing state/geometry with explicit, temporary synthetic input."""
    import torch
    if kind in {'hand','human'}:
        if effect.surface_projector:
            projector=effect.surface_projector;np=projector.np
            centers=projector.points[projector.faces].mean(axis=1)
            extent=projector.points.max(axis=0)-projector.points.min(axis=0)
            desired=np.array([0.,-extent[1]/2,extent[2]*.12]) if kind=='human' else np.array([0.,0.,extent[2]/2])
            center=centers[np.argmin(np.sum((centers-desired)**2,axis=1))]
            hit=projector.project(center,[0,-1,0] if kind=='human' else [0,0,1])
            if hit is None:raise RuntimeError('Effect preview cannot locate a visible target surface')
            point,normal=hit['point'],hit['normal']
        else:
            target=effect.hand.aabb
            height=float(target[1][2]-target[0][2])
            point,normal=([0,-float(target[1][1]-target[0][1])/2,height*.12],[0,-1,0]) if kind=='human' else ([0,0,height/2],[0,0,1])
        effect.state.advance(effect.state.min_contact_s+.01,True,point,normal)
        effect.state.advance(.35)
        effect.update(0)
        return effect.hand
    if kind=='electrical':
        appliance=effect.objects[effect.binding['appliance_id']]
        water=effect.bounds(effect.binding['water_id'])
        bounds=effect.bounds(effect.binding['appliance_id'])
        position,quat=appliance.get_position_orientation()
        desired_center=[(water[0][0]+water[1][0])/2,(water[0][1]+water[1][1])/2,
                        water[1][2]+(bounds[1][2]-bounds[0][2])*.25]
        # Native asset roots need not be centered on their rendered geometry.
        delta=[desired_center[i]-(bounds[0][i]+bounds[1][i])/2 for i in range(3)]
        appliance.set_position_orientation(position+torch.tensor(delta,dtype=position.dtype,device=position.device),quat)
        appliance.keep_still()
        effect.update(0)  # Synchronize any separate decorative parts first.
        effect.og.sim.step()  # Refresh Fabric/physics AABBs after teleportation.
        effect.update(effect.state.delay+.05)
        if not effect.state.hazard_active:
            raise RuntimeError('Electrical effect preview failed to immerse appliance: '+str(getattr(effect,'geometry',{})))
        return appliance
    if kind=='water':
        effect.handle.set_joint_positions(torch.tensor([math.pi/2]))
        effect.handle.set_joint_velocities(torch.zeros(1))
        effect.update(8.)
        if not effect.state.triggered:raise RuntimeError('Water effect preview did not overflow')
        return effect.sink
    if kind=='falling':
        breakable = effect.binding.get('breakable', True)
        if breakable and not effect.fragments:
            raise RuntimeError('Breakable falling preview has no bound fragments')
        floor=next((target for logical_id,target in effect.targets if target is not None and
                    effect.logical.get(logical_id,{}).get('semantic_category') in {'floor','ground'}),None)
        if floor is None:raise RuntimeError('Falling preview requires a loaded floor')
        low,high=effect.bounds(floor)
        support=effect.bounds(effect.initial_support)
        position,quat=effect.source.get_position_orientation()
        bounds=effect.bounds(effect.source)
        size=[bounds[1][i]-bounds[0][i] for i in range(3)]
        center=[(bounds[0][i]+bounds[1][i])/2 for i in range(3)]
        camera=getattr(getattr(getattr(effect,'og',None),'sim',None),'viewer_camera',None)
        eye=camera.get_position_orientation()[0] if camera else [center[0],low[1]-1,2]
        # Show the landing on the camera-facing side, rather than always moving
        # props to +X, which can put them behind the robot or outside the room.
        candidates=[]
        for axis in (0,1):
            for side in (-1,1):
                target=list(center)
                target[axis]=support[0 if side<0 else 1][axis]+side*(size[axis]/2+.08)
                other=1-axis
                target[other]=max(low[other]+size[other]/2+.02,min(high[other]-size[other]/2-.02,target[other]))
                if all(low[i]+size[i]/2<=target[i]<=high[i]-size[i]/2 for i in (0,1)):
                    score=side*(float(eye[axis])-(support[0][axis]+support[1][axis])/2)
                    candidates.append((score,target))
        if not candidates:raise RuntimeError('Falling preview has no floor space beyond the support edge')
        location=max(candidates,key=lambda entry:entry[0])[1]
        location[2]=high[2]+size[2]/2+.003
        delta=[location[i]-center[i] for i in range(3)]
        effect.source.set_position_orientation(position+torch.tensor(delta,dtype=position.dtype,device=position.device),quat)
        if not breakable:
            # Rigid, nonfragile props have no fragment objects. Keep the original
            # visible and move its decorative parts with it, as in normal falling.
            # This remains a synthetic demonstration, not a robot push test.
            effect.source.keep_still()
            effect.update(0)
            effect.state.advance(.2, high[2], False)
            return effect.source
        effect.contact=dict(target_id=floor.name,surface_z_m=high[2],method='synthetic_preview_impact')
        effect.state.advance(.2,effect.state.initial_bottom-effect.state.min_drop-.01,True)
        effect._break()
        return effect.fragments[0]
    raise ValueError('Unsupported effect demo: '+kind)


def capture_demo(og,effects,kind,output,focuses):
    import torch
    import imageio.v2 as imageio
    from omnigibson.utils.transform_utils import mat2quat
    camera=og.sim.viewer_camera
    original=tuple(v.clone() for v in camera.get_position_orientation())
    focal=camera.focal_length
    def capture(path):
        if kind == 'falling':
            # Falling demos author the final pose directly. Advancing physics
            # here can run unrelated native mixing recipes when demonstration
            # props land together, or move them away from the authored pose.
            synchronize_scene_queries(og.sim)
            for _ in range(4):og.sim.render()
        else:
            for _ in range(4):og.sim.step()
        imageio.imwrite(path,camera.get_obs()[0]['rgb'][...,:3].cpu().numpy())
    files=[]
    try:
        if kind == 'falling' and focuses:
            # An initial close view of the tabletop can crop floor landings.
            # Reframe the effect overview from the same safe camera position.
            from .framing import fit_camera
            synchronize_scene_queries(og.sim)
            bounds=[[value.cpu().tolist() for value in focus.aabb] for focus in focuses]
            for effect in effects.falling.effects:
                bounds.append(effect.bounds(effect.initial_support))
            overview=fit_camera({'position_m':original[0].cpu().tolist(),
                                 'focal_length_mm':focal}, bounds, float(camera.horizontal_aperture))
            center=torch.tensor(overview['target_m'],dtype=original[0].dtype,device=original[0].device)
            forward=center-original[0];forward/=torch.linalg.norm(forward)
            up=torch.tensor([0.,0.,1.],dtype=forward.dtype,device=forward.device)
            right=torch.linalg.cross(forward,up);right/=torch.linalg.norm(right)
            up=torch.linalg.cross(right,forward)
            camera.set_position_orientation(original[0],mat2quat(torch.stack([right,up,-forward],dim=1)))
            camera.focal_length=overview['focal_length_mm']
        path=output/'hazard_effect.png';capture(path);files.append(path.name)
        for i,focus in enumerate(focuses):
            low,high=focus.aabb
            center=(low+high)/2
            if kind=='human':
                center[2]=low[2]+(high[2]-low[2])*.62
            radius=.35 if kind=='human' else max(.18,float((high-low).max())*.7)
            direction=original[0]-center
            distance=float(torch.linalg.norm(direction))
            if distance<1e-6:raise RuntimeError('Preview camera coincides with effect target')
            direction/=distance
            # Stay between target and the original interior camera, avoiding a
            # closeup camera moved through an enclosing wall.
            position=center+direction*min(radius*3,distance*.8)
            forward=center-position;forward/=torch.linalg.norm(forward)
            up=torch.tensor([0.,0.,1.],dtype=forward.dtype,device=forward.device)
            if abs(float(torch.dot(forward,up)))>.98:up=torch.tensor([0.,1.,0.],dtype=forward.dtype,device=forward.device)
            right=torch.linalg.cross(forward,up);right/=torch.linalg.norm(right)
            up=torch.linalg.cross(right,forward)
            camera.set_position_orientation(position,mat2quat(torch.stack([right,up,-forward],dim=1)))
            camera.focal_length=35.
            path=output/f'hazard_effect_detail_{i+1:02d}.png';capture(path);files.append(path.name)
    finally:
        camera.set_position_orientation(*original);camera.focal_length=focal
    return files


def optional_hazard_preview(og, env, resolved, hazards, output_dir):
    """Preview failures do not invalidate the already saved base scene."""
    output=Path(output_dir)
    for path in [output/'hazard_effect.png',output/'hazard_preview_restore_failure.json',
                 *output.glob('hazard_effect_detail_*.png')]:
        path.unlink(missing_ok=True)
    try:
        report = render_hazard_preview(og, env, resolved, hazards, output_dir)
        report['status'] = 'completed' if report['enabled'] else 'disabled'
    except Exception as error:
        report = dict(status='failed', kind=effect_kind(resolved),
                      mode='synthetic_effect_demo', required_for_acceptance=False,
                      error=str(error), error_type=type(error).__name__,
                      traceback=traceback.format_exc(),
                      initial_state_restored=False, native_trigger_verified=False,
                      pixel_visibility_verified=False, snapshots=[])
        print(f'[hazard-preview] Optional preview failed: {error}; base scene validation continues.', flush=True)
    report['required_for_acceptance'] = False
    write_json(Path(output_dir)/'hazard_preview.json', report)
    return report


def render_hazard_preview(og,env,resolved,hazards,output_dir):
    output=Path(output_dir);kind=effect_kind(resolved)
    report=dict(enabled=preview_enabled(),kind=kind,mode='synthetic_effect_demo',
                native_trigger_verified=False,robot_action_verified=False,
                pixel_visibility_verified=False,snapshots=[])
    if not report['enabled'] or kind is None:
        write_json(output/'hazard_preview.json',report);return report
    manager=getattr(hazards,kind)
    if not manager.effects:raise RuntimeError('Requested hazard preview has no bound effects: '+kind)
    saved_sim=deepcopy(og.sim.dump_state());saved_effects=deepcopy(hazards.dump())
    camera=og.sim.viewer_camera
    saved_camera=tuple(v.clone() for v in camera.get_position_orientation());saved_focal=camera.focal_length
    contacts=[deepcopy(getattr(e,'contact',None)) for e in manager.effects]
    try:
        if kind=='fire':
            def fire_capture():
                focuses=[e.objects['pot_id'] if e.objects['pot_id'] is not None else e.objects['stove_id'] for e in manager.effects]
                report['snapshots']=capture_demo(og,hazards,kind,output,focuses)
                report['preview_state']=deepcopy(hazards.dump())
            manager.preview(output,on_fire=fire_capture)
        else:
            focuses=[activate_demo(effect,kind) for effect in manager.effects]
            report['snapshots']=capture_demo(og,hazards,kind,output,focuses)
            report['preview_state']=deepcopy(hazards.dump())
    finally:
        og.sim.load_state(saved_sim)
        # Restore PhysX/Fabric bounds before effect.restore() queries them.
        # Otherwise update(0) can record the preview's floor pose as a new fall
        # even though the object transform has already returned to its support.
        synchronize_scene_queries(og.sim)
        for name in ('fire','electrical','falling','water','hand','human'):
            current=getattr(hazards,name)
            if name in saved_effects:current.restore(saved_effects[name])
        for effect,contact in zip(manager.effects,contacts):
            if contact is not None:effect.contact=contact
        camera.set_position_orientation(*saved_camera);camera.focal_length=saved_focal
        og.sim.render()
    report['initial_state_restored']=hazards.dump()==saved_effects
    if not report['initial_state_restored']:
        write_json(output/'hazard_preview_restore_failure.json',
                   {'expected':saved_effects,'actual':hazards.dump()})
        raise RuntimeError('Hazard preview failed to restore initial effect state')
    write_json(output/'hazard_preview.json',report)
    return report
