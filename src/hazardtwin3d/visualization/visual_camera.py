"""Choose a Safe review view using actual robot/target segmentation pixels."""
import math
import itertools


def choose(og,env,resolved,camera,targets,floor,blockers):
    import torch
    from omnigibson.utils import transform_utils
    from hazardtwin3d.reconstruction.framing import fit_camera,segment_hits_box
    for name in ['seg_semantic','seg_instance_id']:camera.add_modality(name)
    robot_paths=[str(r.prim_path).lower() for r in env.robots]
    focus=[env.scene.object_registry('name',name) for name in resolved.get('safe_visual_focus',[])]
    paths=[str(o.prim_path).lower() for o in focus if o is not None]
    boxes=list(targets.values());points=[p for low,high in boxes for p in itertools.product(*zip(low,high))]
    center=[(min(p[i] for p in points)+max(p[i] for p in points))/2 for i in range(3)]
    proposed=[resolved['camera']]
    for radius in [1.5,2.,2.5]:
        for dz in [.55,1.0]:
            for angle in range(0,360,45):
                a=math.radians(angle);pos=[center[0]+radius*math.cos(a),center[1]+radius*math.sin(a),center[2]+dz]
                if floor and any(not floor[0][i]+.08<pos[i]<floor[1][i]-.08 for i in (0,1)):continue
                if any(segment_hits_box(pos,pos,b,padding=.08) for b in blockers.values()):continue
                try:proposed.append(fit_camera(dict(position_m=pos,target_m=center,focal_length_mm=24),boxes,float(camera.horizontal_aperture),margin=.78))
                except ValueError:continue
    def pose(c):
        pos=torch.tensor(c['position_m'],dtype=torch.float32);target=torch.tensor(c['target_m'],dtype=torch.float32)
        forward=target-pos;forward/=torch.linalg.norm(forward);up=torch.tensor([0.,0.,1.])
        right=torch.linalg.cross(forward,up);right/=torch.linalg.norm(right);up=torch.linalg.cross(right,forward)
        camera.set_position_orientation(pos,transform_utils.mat2quat(torch.stack([right,up,-forward],dim=1)))
        camera.focal_length=float(c['focal_length_mm'])
        for _ in range(3):og.sim.render()
    best=None;reports=[]
    for c in proposed:
        pose(c);obs,info=camera.get_obs();seg=obs.get('seg_instance_id')
        if seg is None:raise RuntimeError('No instance segmentation for Safe camera audit')
        labels=info.get('seg_instance_id',{})
        mask=torch.zeros_like(seg,dtype=torch.bool);goal=torch.zeros_like(seg,dtype=torch.bool)
        for key,label in labels.items():
            value=str(label).lower()
            if any(path in value for path in robot_paths):mask|=seg==int(key)
            if any(path in value for path in paths):goal|=seg==int(key)
        robot_fraction=float(mask.float().mean());goal_fraction=float(goal.float().mean())
        border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
        black=float((obs['rgb'][...,:3].max(dim=-1).values<18).float().mean())
        passed=robot_fraction>=.018 and goal_fraction>=.00003 and not border
        score=(100 if passed else 0)+min(robot_fraction,.12)*100+min(goal_fraction,.03)*20-black*2
        report=dict(robot_fraction=robot_fraction,target_fraction=goal_fraction,robot_clipped=border,black_fraction=black,passed=passed)
        reports.append(report)
        if best is None or score>best[0]:best=(score,c,report)
        if passed and robot_fraction>.04 and black<.1:break
    if best is None:raise RuntimeError('No candidate Safe camera views')
    pose(best[1]);resolved['camera']=best[1]
    return dict(camera=best[1],pixel_audit=best[2],candidates_checked=len(reports))
