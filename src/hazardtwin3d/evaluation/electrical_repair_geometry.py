"""Optional read-only geometry snapshots for offline electrical layout repair.

These snapshots contain the settled native meshes used by the live verifier.
Offline solutions are proposals; every accepted demonstration still runs physics.
"""
import json
from pathlib import Path
import numpy as np


def save_settling_sample(runtime, step):
    """Read-only evidence for initial drift failures, before a verifier exists."""
    from hazardtwin3d.evaluation.runner import plain
    obj=runtime.target
    position,orientation=obj.get_position_orientation()
    sample=dict(step=step,position_m=plain(position),orientation_xyzw=plain(orientation),
        bounds=plain(obj.aabb),linear_velocity_m_s=plain(obj.get_linear_velocity()),
        angular_velocity_rad_s=plain(obj.get_angular_velocity()),
        contacts=[dict(body0=str(c.body0),body1=str(c.body1),position_m=plain(c.position),
                       normal=plain(c.normal)) for c in obj.contact_list()])
    with (Path(runtime.output)/'electrical_settling_trace.jsonl').open('w' if step==0 else 'a') as stream:
        stream.write(json.dumps(sample)+'\n')


def save_snapshot(verifier, runtime, binding):
    from hazardtwin3d.reconstruction.mesh_manipulation import array, live_pose
    packed = {}
    rows = []
    for kind, bodies in [('robot', verifier.world.robot_bodies), ('obstacle', verifier.world.obstacles)]:
        for body in bodies:
            index = len(rows)
            packed[f'v{index}'] = body.vertices
            packed[f'f{index}'] = np.asarray(body.mesh.faces, dtype=np.int32)
            rows.append(dict(kind=kind, name=body.name, link=body.link, owner=body.owner,
                             pose=body.pose.tolist()))
    obj = runtime.target
    metadata = dict(
        bodies=rows, base=verifier.base.tolist(), urdf=str(verifier.robot.urdf_path),
        joint_positions=array(verifier.robot.get_joint_positions()).tolist(),
        arm_names=verifier.kinematics.arm_names,
        fixed_positions={k:float(v) for k,v in verifier.kinematics.fixed_positions.items()},
        arm=verifier.arm, indices=verifier.indices.tolist(),
        finger_indices=verifier.finger_indices.tolist(),
        finger_links=list(verifier.robot.finger_link_names[verifier.arm]),
        ignored_self=[sorted(pair) for pair in verifier.world.ignored_self],
        mounted_pairs=[list(pair) for pair in verifier.world.mounted_pairs],
        target=obj.name, target_root_link=obj.root_link.name,
        target_root_pose=live_pose(obj.root_link).tolist(), target_scale=array(obj.scale).tolist(),
        target_bounds=[array(x).tolist() for x in obj.aabb],
        target_root_bounds=[array(x).tolist() for x in obj.root_link.aabb],
        binding=binding, sink_bounds=np.asarray(runtime.bounds(binding['sink_id'])).tolist(),
        basin_wall_m=float(runtime.settings['basin_wall_m']),
        scope='settled collision geometry; not evidence of physical task success')
    directory=Path(verifier.directory)
    np.savez_compressed(directory/'repair_geometry.npz', **packed)
    (directory/'repair_geometry.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')


class RepairSnapshot:
    """Reconstruct the exact verifier mesh world without starting the simulator."""
    def __init__(self, directory):
        from hazardtwin3d.reconstruction.mesh_motion import TriangleBody, MeshWorld, URDFKinematics
        directory=Path(directory)
        self.metadata=json.loads((directory/'repair_geometry.json').read_text())
        self.base=np.asarray(self.metadata['base'])
        self.q=np.asarray(self.metadata['joint_positions'])[self.metadata['indices']]
        self.kinematics=URDFKinematics(self.metadata['urdf'],self.metadata['arm_names'],
                                     self.metadata['fixed_positions'])
        robot,obstacles=[],[]
        with np.load(directory/'repair_geometry.npz') as packed:
            for index,row in enumerate(self.metadata['bodies']):
                body=TriangleBody(row['name'],row['link'],packed[f'v{index}'],packed[f'f{index}'],
                                  np.asarray(row['pose']),owner=row['owner'])
                (robot if row['kind']=='robot' else obstacles).append(body)
        self.world=MeshWorld(robot,obstacles,
            [frozenset(pair) for pair in self.metadata['ignored_self']],
            [tuple(pair) for pair in self.metadata['mounted_pairs']])

    def poses(self,q):
        return {name:self.base@pose for name,pose in self.kinematics.poses(q).items()}

    def candidate(self,annotation):
        from scipy.spatial.transform import Rotation
        from hazardtwin3d.evaluation.electrical_fixed_grasps import fixed_grasp_candidate
        root=np.asarray(self.metadata['target_root_pose'])
        return fixed_grasp_candidate(annotation,self.metadata['target_scale'],root[:3,3],
                                     Rotation.from_matrix(root[:3,:3]).as_quat())

    def solve_grasp(self,annotation,attempts=8,check_transfer_paths=False):
        from hazardtwin3d.evaluation.electrical_fixed_grasps import fixed_waypoints,transfer_waypoints
        from hazardtwin3d.reconstruction.mesh_motion import plan_joint_path
        candidate=self.candidate(annotation)
        lift=float(annotation.get('trial_lift_m',.03))
        steps=fixed_waypoints(candidate,lift)
        steps+=transfer_waypoints(steps[-1]['pose'],
            np.asarray(self.metadata['target_bounds'])+[0,0,lift],self.metadata['sink_bounds'])
        original={body:body.pose.copy() for body in self.world.obstacles}
        self.world.payloads={}
        q=self.q.copy();result=[]
        target=self.metadata['target']
        fingers=set(self.metadata['finger_links'])
        try:
            for step in steps:
                stage=step['stage']
                for body,pose in original.items():body.set_pose(pose)
                allowed={(link,target) for link in fingers} if stage!='approach' else set()
                if stage in ('lift','clear_rim','above_basin'):
                    allowed.add(('panda_hand',target))
                    self.world.payloads={body:('panda_hand',np.linalg.inv(candidate['pose'])@pose)
                                         for body,pose in original.items() if body.owner==target}
                valid=lambda joints:self.world.check(self.poses(joints),allowed)
                solution,rejected=self.kinematics.inverse(np.linalg.inv(self.base)@step['pose'],q,
                                                          attempts=attempts,valid=valid)
                result.append(dict(stage=stage,ik=solution,last_collision=self.world.last_collision,
                                   kinematic_candidates=len(rejected)))
                if solution is None:return dict(passed=False,failed_stage=stage,stages=result)
                if check_transfer_paths and stage in ('clear_rim','above_basin'):
                    path=plan_joint_path(q,solution['q'],self.kinematics.bounds,valid,timeout=2.)
                    result[-1]['transfer_path_verified']=path is not None
                    if path is None:
                        return dict(passed=False,failed_stage=stage+'_path',stages=result)
                q=np.asarray(solution['q'])
            return dict(passed=True,stages=result)
        finally:
            self.world.payloads={}
            for body,pose in original.items():body.set_pose(pose)
