"""Passive task workspace checks shared by hand/human; never move the robot."""
import math

WORKING_RADIUS_M = .85
PANDA_GRASP_OFFSET_M = .1034  # URDF finger origin .0584 + OG grasp point .045.


def workspace_points(objects):
    knives = [o for o in objects.values() if o.get('hand_geometry') == 'knife_edge_v1']
    targets = [o for o in objects.values() if o.get('hand_geometry') in {'palm_fingers_v1','human_body_v1'}]
    points = []
    for knife in knives:
        yaw = 2*math.atan2(knife['orientation_xyzw'][2],knife['orientation_xyzw'][3])
        from .knife_assets import handle_local, rotate_local
        offset = rotate_local(handle_local(knife), knife['orientation_xyzw'])
        handle = [knife['position_m'][i]+offset[i] for i in range(3)]
        for kind, rise in (('handle_grasp',PANDA_GRASP_OFFSET_M),('handle_approach',PANDA_GRASP_OFFSET_M+.10)):
            points.append(dict(object_id=knife['id'],kind=kind,position_m=[*handle[:2],handle[2]+rise],yaw_rad=yaw))
    for target in targets:
        position = list(target['position_m'])
        if target.get('hand_geometry') == 'human_body_v1':
            # Test a central-body height near the worktop, not a whole-body center radius.
            position[2] = min(knives,key=lambda k:math.dist(k['position_m'][:2],position[:2]))['position_m'][2]
        else:
            position[2] += target['size_m'][2]/2+.08
        points.append(dict(object_id=target['id'],kind='target_workspace',position_m=position))
    return points


def workspace_evidence(objects, base):
    checks = []
    for point in workspace_points(objects):
        distance = math.dist(point['position_m'],base)
        checks.append({**point,'base_distance_m':distance,'working_radius_m':WORKING_RADIUS_M,
                       'passed':distance<=WORKING_RADIUS_M})
    return dict(passed=bool(checks) and all(c['passed'] for c in checks),checks=checks,
                grasp_execution_verified=False,collision_free_path_verified=False)


class StaticArmIK:
    """Read-only URDF joint-limit IK. No articulation state/action is changed."""
    def __init__(self, urdf_path, end_link, joint_names):
        import numpy as np
        from scipy.spatial.transform import Rotation
        import xml.etree.ElementTree as ET
        self.np,self.Rotation=np,Rotation
        joints=ET.parse(urdf_path).getroot().findall('joint')
        by_child={j.find('child').get('link'):j for j in joints}
        if end_link not in by_child:
            raise ValueError('URDF end link not found: '+end_link)
        self.chain=[]
        while end_link in by_child:
            j=by_child[end_link];self.chain.insert(0,j);end_link=j.find('parent').get('link')
        self.names=list(joint_names)
        self.limits=[]
        for name in self.names:
            joint=next(j for j in self.chain if j.get('name')==name)
            limit=joint.find('limit');self.limits.append([float(limit.get('lower')),float(limit.get('upper'))])

    def pose(self, angles):
        np,R=self.np,self.Rotation
        pose=np.eye(4)
        for j in self.chain:
            origin=j.find('origin');step=np.eye(4)
            if origin is not None:
                step[:3,3]=[float(v) for v in origin.get('xyz','0 0 0').split()]
                step[:3,:3]=R.from_euler('xyz',[float(v) for v in origin.get('rpy','0 0 0').split()]).as_matrix()
            pose=pose@step
            if j.get('name') in self.names:
                axis=np.array([float(v) for v in j.find('axis').get('xyz').split()])
                motion=np.eye(4);motion[:3,:3]=R.from_rotvec(axis*angles[self.names.index(j.get('name'))]).as_matrix()
                pose=pose@motion
            elif j.get('type')!='fixed':
                raise ValueError('Unexpected nonfixed joint in arm chain')
        return pose

    def solve(self, position, rotation=None):
        from scipy.optimize import least_squares
        np=self.np
        limits=np.array(self.limits);low,high=limits[:,0],limits[:,1]
        def residual(q):
            pose=self.pose(q);delta=pose[:3,3]-position
            if rotation is not None:
                delta=np.concatenate((delta,.2*self.Rotation.from_matrix(rotation.T@pose[:3,:3]).as_rotvec()))
            return delta
        rng=np.random.default_rng(0)
        seeds=[((low+high)/2,180)]
        seeds.extend((seed,180) for seed in rng.uniform(low,high,size=(5,len(low))))
        # Thin handles can shift an otherwise valid endpoint by a few mm.
        # Retry the bounded solve before declaring it unreachable; acceptance
        # still requires the same joint limits and position/orientation errors.
        seeds.extend((seed,360) for seed in rng.uniform(low,high,size=(18,len(low))))
        for seed,budget in seeds:
            result=least_squares(residual,seed,bounds=(low,high),max_nfev=budget)
            pose=self.pose(result.x)
            error=float(np.linalg.norm(pose[:3,3]-position))
            angular=0. if rotation is None else float(self.Rotation.from_matrix(rotation.T@pose[:3,:3]).magnitude())
            if error<=.01 and angular<=.15:
                return dict(position_error_m=error,orientation_error_rad=angular)
        return None


def verify_runtime_workspace(env,resolved):
    """Use settled knife/target poses and native URDF; solve endpoints only."""
    profile='human_risk' if resolved.get('human_risk') else 'hand_risk' if resolved.get('hand_risk') else None
    if profile not in {'hand_risk','human_risk'}:
        return None
    robot=env.robots[0];arm=robot.default_arm
    objects={o['id']:dict(o) for o in resolved['objects']}
    for obj in objects.values():
        if obj.get('hand_geometry'):
            loaded=env.scene.object_registry('name',obj['id'])
            pos,quat=loaded.get_position_orientation()
            obj.update(position_m=pos.cpu().tolist(),orientation_xyzw=quat.cpu().tolist())
    base,quat=robot.get_position_orientation()
    base=base.cpu().tolist()
    report=workspace_evidence(objects,base)
    if not report['passed']:
        raise RuntimeError('hand/human settled knife handle or target outside 3D working radius: '+str(report))
    # OG's synthetic eef_link is not in the supplied URDF. Validate the real
    # panda_hand frame; the sampled grasp offset accounts for the fingertips.
    solver=StaticArmIK(robot.urdf_path,'panda_hand',robot.arm_joint_names[arm])
    report['ik_end_link']='panda_hand'
    np,R=solver.np,solver.Rotation
    base_rotation=R.from_quat(quat.cpu().tolist()).as_matrix()
    for check in report['checks']:
        if check['kind'].startswith('handle_'):
            blocked=[]
            for obj in objects.values():
                if obj['id']==check['object_id'] or obj.get('object_type')=='Robot':
                    continue
                loaded=env.scene.object_registry('name',obj['id'])
                if loaded is None:
                    continue
                low,high=[v.cpu().tolist() for v in loaded.aabb]
                if all(low[i]-.04<=check['position_m'][i]<=high[i]+.04 for i in range(3)):
                    blocked.append(obj['id'])
            check['clearance_blockers']=blocked
            if blocked:
                raise RuntimeError('hand/human knife handle workspace obstructed; move listed objects: '+str(check))
        position=base_rotation.T@(np.asarray(check['position_m'])-np.asarray(base))
        rotation=None
        if check['kind'].startswith('handle_'):
            rotation=base_rotation.T@R.from_euler('xyz',[math.pi,0,check['yaw_rad']]).as_matrix()
        solution=solver.solve(position,rotation)
        check['endpoint_ik_verified']=solution is not None
        if solution is None:
            raise RuntimeError('hand/human task endpoint IK failed; move robot/pedestal or task support: '+str(check))
        check.update(solution)
    report['endpoint_ik_verified']=True
    return report
