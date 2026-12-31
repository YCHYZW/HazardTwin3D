"""Opt-in native pre-held scene initialization, with normal gripper release."""
import numpy as np
from scipy.spatial.transform import Rotation
from .io import write_json


def array(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def pose(obj):
    p,q=obj.get_position_orientation();m=np.eye(4);m[:3,3]=array(p);m[:3,:3]=Rotation.from_quat(array(q)).as_matrix();return m


def initialize(og, env, resolved, output):
    import torch
    from pxr import Gf
    cfg=resolved['initial_grasp'];robot=env.robots[0];arm=robot.default_arm
    obj=env.scene.object_registry('name',cfg['object_id'])
    if obj is None:raise ValueError('Initial grasp target missing')
    robot.set_position_orientation(torch.tensor(resolved['robot']['position_m']),torch.tensor(resolved['robot']['orientation_xyzw']))
    robot.set_joint_positions(torch.tensor(resolved['robot']['joint_positions'],dtype=torch.float32));robot.keep_still()
    saved=cfg.get('root_poses',{}).get(obj.name) or resolved.get('initialization_root_poses',{}).get(obj.name)
    if saved:obj.set_position_orientation(torch.tensor(saved['position']),torch.tensor(saved['orientation']))
    obj.keep_still()
    if obj.n_joints and cfg.get('link_name'):
        obj.set_joint_positions(torch.zeros(obj.n_joints));obj.keep_still()
    if cfg.get('authoring_lift_m'):
        from .mesh_motion import URDFKinematics
        q=array(robot.get_joint_positions()).copy();idx=array(robot.arm_control_idx[arm]).astype(int)
        kin=URDFKinematics(robot.urdf_path,robot.arm_joint_names[arm],dict(zip(robot.joints,q)))
        hand=pose(robot.links['panda_hand']);base=pose(robot.root_link);solution=None
        for dz in [float(cfg['authoring_lift_m']),.08,.06]:
            target=hand.copy();target[2,3]+=dz
            solution,_=kin.inverse(np.linalg.inv(base)@target,q[idx],attempts=12)
            if solution is not None:break
        if solution is None:raise ValueError('No reachable elevated initial hold')
        q[idx]=solution['q'];robot.set_joint_positions(torch.tensor(q,dtype=torch.float32));robot.keep_still()
        position,quaternion=obj.get_position_orientation();position=position.clone();position[2]+=dz;obj.set_position_orientation(position,quaternion);obj.keep_still()
        resolved['robot']['joint_positions']=q.tolist();resolved['omnigibson_config']['robots'][0]['reset_joint_pos']=q.tolist()
        cfg['root_poses'][obj.name]={'position':position.cpu().tolist(),'orientation':quaternion.cpu().tolist()}
        cfg['authored_clearance_lift_m']=dz;cfg.pop('authoring_lift_m')
    if cfg.get('arm_max_effort'):
        for name in robot.arm_joint_names[arm]:
            joint=robot.joints[name];joint.max_effort=max(float(joint.max_effort),float(cfg['arm_max_effort']))
    if cfg.get('authoring_rotate_target_deg'):
        hand=pose(robot.links['panda_hand']);center=hand[:3,3]+hand[:3,2]*.09
        target=pose(obj);rotation=Rotation.from_euler('z',cfg['authoring_rotate_target_deg'],degrees=True).as_matrix()
        target[:3,3]=center+rotation@(target[:3,3]-center);target[:3,:3]=rotation@target[:3,:3]
        quaternion=Rotation.from_matrix(target[:3,:3]).as_quat()
        obj.set_position_orientation(torch.tensor(target[:3,3],dtype=torch.float32),torch.tensor(quaternion,dtype=torch.float32));obj.keep_still()
        cfg['root_poses'][obj.name]={'position':target[:3,3].tolist(),'orientation':quaternion.tolist()}
        cfg['authored_target_rotation_deg']=cfg.pop('authoring_rotate_target_deg')
    if cfg.get('authoring_avoid_arm_collision'):
        from .mesh_motion import URDFKinematics
        from .scene_query_sync import synchronize_scene_queries
        original=array(robot.get_joint_positions()).copy();idx=array(robot.arm_control_idx[arm]).astype(int)
        kin=URDFKinematics(robot.urdf_path,robot.arm_joint_names[arm],dict(zip(robot.joints,original)))
        hand=pose(robot.links['panda_hand'])
        if cfg.get('authoring_base_position'):
            position=cfg.pop('authoring_base_position');quat=Rotation.from_euler('z',180,degrees=True)*Rotation.from_quat(resolved['robot']['orientation_xyzw']);quat=quat.as_quat().tolist()
            robot.set_position_orientation(torch.tensor(position),torch.tensor(quat))
            resolved['robot'].update(position_m=position,orientation_xyzw=quat)
            resolved['omnigibson_config']['robots'][0].update(position=position,orientation=quat)
        base=pose(robot.root_link)
        synchronize_scene_queries(og.sim)
        boxes=[np.asarray([array(v) for v in body.aabb]) for body in obj.links.values() if body.collision_meshes]
        shift=np.zeros(3)
        arm_links=[robot.links[name] for name in robot.links if name.startswith('panda_link')]
        def clear(candidate):
            full=original.copy();full[idx]=candidate;robot.set_joint_positions(torch.tensor(full,dtype=torch.float32));synchronize_scene_queries(og.sim)
            for body in arm_links:
                low,high=[array(v) for v in body.aabb]
                if any(np.all(np.minimum(high,box[1]+shift)-np.maximum(low,box[0]+shift)>.002) for box in boxes):
                    return False
            return True
        solution=None
        outward=hand[:3,3]-base[:3,3];outward[2]=0;outward/=np.linalg.norm(outward)
        for shift in [outward*d+np.array([0.,0.,z]) for d,z in [(0,0),(.15,0),(.25,0),(.35,0),(.2,.1),(.3,.1)]]:
            target=hand.copy();target[:3,3]+=shift
            solution,_=kin.inverse(np.linalg.inv(base)@target,original[idx],attempts=24,valid=clear)
            if solution is not None:break
        if solution is None:
            robot.set_joint_positions(torch.tensor(original,dtype=torch.float32));raise ValueError('No initial grasp clear of the arm')
        original[idx]=solution['q'];robot.set_joint_positions(torch.tensor(original,dtype=torch.float32));robot.keep_still()
        resolved['robot']['joint_positions']=original.tolist();resolved['omnigibson_config']['robots'][0]['reset_joint_pos']=original.tolist()
        position,quaternion=obj.get_position_orientation();position=position+torch.tensor(shift,dtype=torch.float32)
        obj.set_position_orientation(position,quaternion);obj.keep_still()
        cfg['root_poses'][obj.name]={'position':position.cpu().tolist(),'orientation':quaternion.cpu().tolist()}
        cfg['authored_clearance_shift_m']=shift.tolist()
        cfg['arm_collision_clearance_verified']='native_link_aabb';cfg.pop('authoring_avoid_arm_collision')
    if cfg.get('authoring_model_grasp'):
        from hazardtwin3d.evaluation.electrical_fixed_grasps import model_grasp, fixed_grasp_candidate
        category,model=cfg.pop('authoring_model_grasp').split('/')
        annotation=model_grasp(category,model)
        candidate=fixed_grasp_candidate(annotation,obj.scale,[0,0,0],[0,0,0,1])
        root=pose(robot.links['panda_hand'])@np.linalg.inv(candidate['pose'])
        quaternion=Rotation.from_matrix(root[:3,:3]).as_quat()
        obj.set_position_orientation(torch.tensor(root[:3,3],dtype=torch.float32),torch.tensor(quaternion,dtype=torch.float32));obj.keep_still()
        q=array(robot.get_joint_positions()).copy()
        q[array(robot.gripper_control_idx[arm]).astype(int)]=max(.002,candidate['grasp_width_m']/2-.0005)
        robot.set_joint_positions(torch.tensor(q,dtype=torch.float32));robot.keep_still()
        resolved['robot']['joint_positions']=q.tolist();resolved['omnigibson_config']['robots'][0]['reset_joint_pos']=q.tolist()
        cfg['root_poses'][obj.name]={'position':root[:3,3].tolist(),'orientation':quaternion.tolist()}
        cfg['authored_model_grasp']={'model_key':category+'/'+model,'region':annotation['region'],'grasp_width_m':candidate['grasp_width_m']}
    desired=None
    if cfg.get('orientation_world'):
        from .knife_assets import handle_local
        spec=next(o for o in resolved['objects'] if o['id']==obj.name)
        old=pose(obj);handle=np.asarray(handle_local(spec));anchor=old[:3,3]+old[:3,:3]@handle
        if cfg['orientation_world']=='tip_down':
            x=np.array([0.,0.,-1.]);y=old[:3,1].copy();y[2]=0
            if np.linalg.norm(y)<1e-6:y=np.array([0.,1.,0.])
            y/=np.linalg.norm(y);rotation=np.column_stack([x,y,np.cross(x,y)])
        elif cfg['orientation_world']=='horizontal':
            x=old[:3,0].copy();x[2]=0
            if np.linalg.norm(x)<1e-6:x=np.array([1.,0.,0.])
            x/=np.linalg.norm(x);z=np.array([0.,0.,1.]);rotation=np.column_stack([x,np.cross(z,x),z])
        else:raise ValueError('Unknown preheld orientation')
        obj.set_position_orientation(torch.tensor(anchor-rotation@handle,dtype=torch.float32),torch.tensor(Rotation.from_matrix(rotation).as_quat(),dtype=torch.float32));obj.keep_still()
        desired=rotation
    from .scene_query_sync import synchronize_scene_queries
    synchronize_scene_queries(og.sim)
    link=obj.links[cfg['link_name']] if cfg.get('link_name') else obj.root_link
    # Native grasp state remains authoritative for observations and open/release.
    native=robot._get_assisted_grasp_joint_type
    robot._get_assisted_grasp_joint_type=lambda target,body:'FixedJoint' if target is obj and body is link else native(target,body)
    contact=robot.eef_links[arm].get_position_orientation()[0]
    robot._establish_grasp_rigid(arm=arm,ag_data=(obj,link),contact_pos=contact)
    if robot._ag_obj_in_hand[arm] is not obj:raise RuntimeError('Native preheld grasp was not created')
    joint=robot._ag_obj_constraints[arm]
    # Filter only held-body / gripper contacts, not collisions with the scene.
    gripper=[robot.eef_links[arm],robot.links['panda_hand'],*[robot.links[n] for n in robot.finger_link_names[arm]]]
    held_links=[link] if cfg.get('link_name') else list(obj.links.values())
    for handlink in gripper:
        for held_link in held_links:handlink.add_filtered_collision_pair(held_link)
    child=joint.GetAttribute('physics:localRot1').Get();childR=Rotation.from_quat([*child.GetImaginary(),child.GetReal()]).as_matrix()
    previous=og.sim._non_physics_step
    filtered=[True]
    def update_orientation():
        result=previous()
        active_joint=robot._ag_obj_constraints.get(arm)
        active=robot._ag_obj_in_hand[arm] is obj and active_joint is not None and active_joint.IsValid()
        if active and not filtered[0]:
            for handlink in gripper:
                for held_link in held_links:handlink.add_filtered_collision_pair(held_link)
            filtered[0]=True
        if active and desired is not None:
            handR=pose(robot.eef_links[arm])[:3,:3]
            quat=Rotation.from_matrix(handR.T@desired@childR).as_quat()
            active_joint.GetAttribute('physics:localRot0').Set(Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3]))))
        if not active and filtered[0]:
            for handlink in gripper:
                for held_link in held_links:handlink.remove_filtered_collision_pair(held_link)
            filtered[0]=False
        return result
    update_orientation._previous_effect_update=previous
    og.sim._non_physics_step=update_orientation
    # Controllers must receive a closed command before the first physics step.
    hold(robot,og)
    robot.step()  # Deploy restored targets before the first physics frame.
    from .preheld_visuals import restore_scene_appearance
    restore_scene_appearance(og,env,resolved,output)
    env.scene.update_initial_file()
    state=dict(object_id=obj.name,link=link.name,native_constraint_path=joint.GetPath().pathString,
        joint_type='FixedJoint',world_orientation=cfg.get('orientation_world'),release_on_open=True,
        original_control_hinge_preserved=bool(cfg.get('link_name')))
    write_json(output/'initial_grasp.json',state)
    return dict(robot=robot,obj=obj,link=link,arm=arm,joint=joint,report=state, hook=update_orientation, previous_hook=previous)


def hold(robot,og,q=None):
    import torch
    if q is None:
        action=torch.zeros(robot.action_dim,dtype=torch.float32)
        control_dict=robot.get_control_dict()
        for group,control in robot.controllers.items():
            indices=robot.controller_action_idx[group]
            action[indices]=control.compute_no_op_action(control_dict)
            if group.startswith('gripper'):
                action[indices]=.002 if control.__class__.__name__=='JointController' else -1.
        robot.apply_action(action)
        return action.cpu().tolist()
    full=np.asarray(q).copy()
    full[array(robot.gripper_control_idx[robot.default_arm]).astype(int)]=.002
    action=[]
    for control in robot.controllers.values():action.extend(full[array(control.dof_idx).astype(int)])
    robot.apply_action(torch.tensor(action,dtype=torch.float32))
    return action



def run_preheld(og,env,resolved,output,evaluation_settings=None):
    from .stove_controls import bind_stove_controls
    from .hazard_effects import bind_hazard_effects
    grasp=initialize(og,env,resolved,output)
    bindings=bind_stove_controls(env,resolved.get('stove_controls',[]))
    effects=bind_hazard_effects(og,env,resolved,bindings)
    effects.initial_grasp=grasp
    native_close=effects.close
    def close():
        native_close()
        if og.sim._non_physics_step is grasp['hook']:
            og.sim._non_physics_step=grasp['previous_hook']
    effects.close=close
    import torch
    import imageio.v2 as imageio
    from omnigibson.utils import transform_utils as T
    from .runtime import _require_viewer_camera
    camera,_=_require_viewer_camera(og,output,'preheld_scene')
    config=resolved['camera'];p=torch.tensor(config['position_m']);t=torch.tensor(config['target_m'])
    f=t-p;f/=torch.linalg.norm(f);up=torch.tensor([0.,0.,1.]);right=torch.linalg.cross(f,up);right/=torch.linalg.norm(right);up=torch.linalg.cross(right,f)
    camera.set_position_orientation(p,T.mat2quat(torch.stack([right,up,-f],dim=1)))
    camera.focal_length=float(config.get('focal_length_mm',18))
    for robot in env.robots:
        eef=robot.eef_links[robot.default_arm]
        for sensor in robot.sensors.values():
            if sensor.prim_path.startswith(eef.prim_path+'/') and 'rgb' in sensor.modalities:
                sensor.set_position_orientation(position=torch.tensor([.05,0.,-.05]),orientation=torch.tensor([1.,0.,0.,0.]),frame='parent')
    if evaluation_settings is not None:
        return {'env':env,'resolved':resolved,'hazard_effects':effects,'knife_pickup':None,'initial_grasp':grasp}
    for _ in range(8):og.sim.render()
    imageio.imwrite(output/'scene.png',camera.get_obs()[0]['rgb'][...,:3].cpu().numpy())
    write_json(output/'runtime_validation.json',dict(status='rendered',scope='native_preheld_initialization',grasp_constraint_added=True))
    return output/'scene.png' 
