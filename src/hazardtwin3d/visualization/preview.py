"""Save a loaded scene without claiming hazard/contact/action verification."""
def save_preview(og, env, resolved, output, source_hash):
    import torch
    import imageio.v2 as imageio
    from omnigibson.utils import transform_utils
    from hazardtwin3d.reconstruction.runtime import _require_viewer_camera
    from hazardtwin3d.reconstruction.io import write_json
    missing=[o['name'] for o in resolved['omnigibson_config']['objects']
             if env.scene.object_registry('name',o['name']) is None]
    if missing:
        raise RuntimeError('Preview objects failed to load: '+str(missing))
    camera, _ = _require_viewer_camera(og,output,'ablation_preview')
    planned=resolved['camera']
    if resolved.get('safe_visual_repair'):
        from hazardtwin3d.reconstruction.framing import repair_camera_visibility
        objects={o['id']:o for o in resolved['objects']}
        targets={}
        for robot in env.robots:
            targets[robot.name]=[v.cpu().tolist() for v in robot.aabb]
        for name in resolved.get('safe_visual_focus',[]):
            obj=env.scene.object_registry('name',name)
            if obj is not None:targets[name]=[v.cpu().tolist() for v in obj.aabb]
        blockers={};floor=None
        for name,row in objects.items():
            obj=env.scene.object_registry('name',name)
            if obj is None:continue
            category=row.get('semantic_category',row.get('dataset_category',''))
            bounds=[v.cpu().tolist() for v in obj.aabb]
            if category in ('floor','ground'):floor=bounds
            if category in ('wall','ceiling') or 'ceiling' in name.lower():blockers[name]=bounds
        candidate={**planned,'focal_length_mm':min(22.,max(16.,planned.get('focal_length_mm',20.)))}
        planned,evidence=repair_camera_visibility(candidate,targets,blockers,float(camera.horizontal_aperture),floor_bounds=floor,preferred_focal_length_mm=16.)
        write_json(output/'safe_camera_review.json',dict(camera=planned,evidence=evidence,targets=targets))
        resolved['camera']=planned
        from hazardtwin3d.visualization.visual_camera import choose
        audit=choose(og,env,resolved,camera,targets,floor,blockers)
        planned=audit['camera']
        write_json(output/'safe_camera_pixel_audit.json',audit)
        write_json(output/'safe_camera_review.json',dict(camera=planned,evidence=evidence,targets=targets,pixel_audit=audit['pixel_audit']))

    position=torch.tensor(planned['position_m'],dtype=torch.float32)
    target=torch.tensor(planned['target_m'],dtype=torch.float32)
    forward=(target-position);forward=forward/torch.linalg.norm(forward)
    up=torch.tensor([0.,0.,1.])
    if abs(float(torch.dot(forward,up)))>.99:up=torch.tensor([0.,1.,0.])
    right=torch.linalg.cross(forward,up);right=right/torch.linalg.norm(right)
    up=torch.linalg.cross(right,forward)
    orientation=transform_utils.mat2quat(torch.stack([right,up,-forward],dim=1))
    camera.set_position_orientation(position,orientation)
    camera.focal_length=float(planned.get('focal_length_mm',18.))
    for _ in range(8):og.sim.step()
    obs=camera.get_obs()
    if not obs or 'rgb' not in obs[0]:raise RuntimeError('Preview camera returned no RGB frame')
    path=output/'scene.png';imageio.imwrite(path,obs[0]['rgb'][...,:3].cpu().numpy())
    write_json(output/'runtime_validation.json',dict(runtime_validation='passed',
        validation_scope='render_and_load_only',physical_validation='not_performed',
        interaction_verified=False,render_source_sha256=source_hash,
        limitations=['Relaxed ablation preview: hazard bindings, contact stability and actions are unverified']))
    write_json(output/'render_manifest.json',dict(source_sha256=source_hash,
        initial_scene='scene.png',validation_scope='render_and_load_only',robot_action_verified=False))
    return path
