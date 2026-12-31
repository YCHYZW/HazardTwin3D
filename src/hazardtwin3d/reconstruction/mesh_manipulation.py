"""Live OmniGibson adapter for triangle meshes and motor-driven manipulation.

Checks operate on a snapshot and restore it afterwards. Object poses and passive
joints are never commanded to manufacture task success. Contact is allowed only
between the target and the gripper during the grasp/action stages.
"""
from copy import deepcopy
import math
import os
import re
from pathlib import Path
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation

from .io import write_json
from .grasp_geometry import (knife_grasp_hand_z, knife_lift_distance,
                             SupportDeparture, gripper_closure_targets)
from .mesh_motion import (URDFKinematics, TriangleBody, MeshWorld, pose_matrix,
                          plan_joint_path, plan_cartesian_path, interpolate)


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def live_pose(link):
    p, q = link.get_position_orientation()
    return pose_matrix(array(p), array(q))


def raw_bilateral_contact_position(robot, obj, arm):
    """Use current PhysX contact positions when the impulse tensor omits a pair."""
    fingers = {robot.links[name].prim_path for name in robot.finger_link_names[arm]}
    links = {link.prim_path: link for link in obj.links.values()}
    touched, measured = set(), []
    for contact in [*obj.contact_list(), *robot.contact_list()]:
        first, second = str(contact.body0), str(contact.body1)
        if second in fingers:
            first, second = second, first
        if first not in fingers or second not in links:
            continue
        # Isaac's raw sensor uses a structured numpy (x,y,z) scalar.
        # np.asarray(record) has shape (), even though it contains XYZ.
        try:
            if len(contact.position) != 3:
                continue
            point = np.asarray([contact.position[i] for i in range(3)], dtype=float)
        except (TypeError, IndexError, ValueError):
            continue
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            continue
        touched.add(first)
        measured.append((links[second], point))
    return measured[0] if measured and fingers and fingers.issubset(touched) else None


def prim_mesh(prim):
    """Triangulate native USD surfaces without convexification or decimation."""
    import trimesh
    from omnigibson.utils.usd_utils import mesh_prim_to_trimesh_mesh, PoseAPI
    kind = str(prim.GetTypeName())
    if kind == 'Sphere':
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=float(prim.GetAttribute('radius').Get()))
    elif kind in ('Cylinder', 'Cone', 'Capsule'):
        radius, height = float(prim.GetAttribute('radius').Get()), float(prim.GetAttribute('height').Get())
        if kind == 'Cylinder':
            mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=64)
        elif kind == 'Cone':
            mesh = trimesh.creation.cone(radius=radius, height=height, sections=64)
            mesh.apply_translation([0, 0, -height / 2])
        else:
            mesh = trimesh.creation.capsule(radius=radius, height=height)
        axis = str(prim.GetAttribute('axis').Get())
        rotation = Rotation.from_euler('y', math.pi / 2) if axis == 'X' else Rotation.from_euler('x', -math.pi / 2) if axis == 'Y' else Rotation.identity()
        transform = np.eye(4)
        transform[:3, :3] = rotation.as_matrix()
        mesh.apply_transform(transform)
    else:
        mesh = mesh_prim_to_trimesh_mesh(prim, include_normals=False, include_texcoord=False, world_frame=False)
    mesh.apply_transform(array(PoseAPI.get_world_pose_with_scale(prim.GetPath().pathString)))
    return mesh


def collect_meshes(env, robot, kinematics, resolved):
    import trimesh
    bodies, obstacles, inventory = [], [], []
    excluded = {b.get('water_id') for b in resolved.get('electrical_hazard', {}).get('basins', [])}
    excluded.update(c.get('water_id') for c in resolved.get('water_controls', []))
    # Visual-only reconstruction objects have no physical collision role.  Do
    # not turn their render meshes back into planning obstacles merely because
    # collect_meshes prefers high-detail visual geometry for physical objects.
    for spec in resolved.get('objects', []):
        if spec.get('visual_only'):
            excluded.update(spec.get('engine_objects') or [spec['id']])
    for obj in env.scene.objects:
        if obj.name in excluded:
            inventory.append(dict(object=obj.name, excluded='non-physical visual or water volume'))
            continue
        for name, link in obj.links.items():
            active_colliders = [mesh for mesh in link.collision_meshes.values()
                                if mesh.collision_enabled]
            # ToggledOn draws a visible overlap sensor on this reserved link.
            # Its visual marker is not appliance material. Retain any link
            # that actually has an enabled physical collider.
            if not active_colliders and re.fullmatch(r'meta__.+_togglebutton_.+_link', name):
                inventory.append(dict(object=obj.name, link=name,
                                      excluded='non-collidable toggle sensor marker'))
                continue
            # OmniGibson marks fillable volumes as guide-purpose meshes. They
            # describe empty container space, not solid container material.
            # Require both the reserved identity and native non-collision state;
            # retain any physical collider or normally rendered geometry.
            if (not active_colliders and re.fullmatch(r'meta__.+_fillable_.+_link', name)
                    and link.visual_meshes
                    and all(getattr(mesh, 'purpose', None) == 'guide'
                            for mesh in link.visual_meshes.values())):
                inventory.append(dict(object=obj.name, link=name,
                                      excluded='non-collidable fillable guide volume',
                                      enabled_physical_colliders=0, visual_purposes=['guide']))
                continue
            if not link.visible and not active_colliders:
                inventory.append(dict(object=obj.name, link=name, excluded='hidden non-collidable marker'))
                continue
            if obj is robot and name not in kinematics.poses(np.zeros(len(kinematics.arm_names))):
                if link.visual_meshes or link.collision_meshes:
                    raise ValueError('Robot mesh link missing from URDF: ' + name)
                continue
            meshes = list(link.visual_meshes.values()) or active_colliders
            if not meshes:
                continue
            parts = []
            for mesh in meshes:
                # Render geometry is preferred, collision geometry is the fallback.
                part = prim_mesh(mesh.prim)
                if len(part.faces):
                    parts.append(part)
            if not parts:
                raise ValueError('No usable triangles for loaded link: ' + link.prim_path)
            combined = trimesh.util.concatenate(parts)
            pose = live_pose(link)
            combined.apply_transform(np.linalg.inv(pose))
            body = TriangleBody(link.prim_path, name, combined.vertices, combined.faces, pose, owner=obj.name)
            body.live_link = link
            (bodies if obj is robot else obstacles).append(body)
            inventory.append(dict(object=obj.name, link=name, triangles=body.triangles,
                                  source='visual_meshes' if link.visual_meshes else 'collision_meshes'))
    if not bodies or not obstacles:
        raise ValueError('Incomplete full-mesh scene: robot or world geometry is empty')
    root_name = next(name for name, link in robot.links.items() if link is robot.root_link)
    robot_ids = {robot.name, resolved.get('robot', {}).get('source_observation_id')}
    mounted = {(root_name, rel['object']) for rel in resolved.get('relations', [])
               if rel.get('predicate') == 'supported_by' and rel.get('subject') in robot_ids}
    ignored = kinematics.adjacent | {frozenset(pair) for pair in robot.disabled_collision_pairs}
    return MeshWorld(bodies, obstacles, ignored, mounted), inventory


def targets_for_scene(resolved):
    """Six hazard profiles use physical knob rotation or grasp-and-lift probes.

    A successful lift proves manipulation, not the downstream hazardous effect.
    Explicit reach targets are useful for controlled simulator regression scenes.
    """
    if 'manipulation_targets' in resolved:
        return deepcopy(resolved['manipulation_targets'])
    targets = []
    for kind, controls in [('water_handle', resolved.get('water_controls', [])),
                           ('stove_knob', resolved.get('stove_controls', []))]:
        for control in controls:
            targets.append(dict(task=kind, object_id=control['object_name'],
                                control=deepcopy(control), action='rotate_passive_joint',
                                required_angle_deg=control.get('on_angle_deg', 30)))
    for profile in ('hand_risk', 'human_risk'):
        for name in resolved.get(profile, {}).get('knife_ids', []):
            targets.append(dict(task=profile, object_id=name, action='grasp_lift', lift_m=.08, knife=True))
    for binding in resolved.get('falling_effects', resolved.get('falling_risk', {}).get('bindings', [])):
        targets.append(dict(task='falling_risk', object_id=binding['object_id'], action='grasp_lift', lift_m=.08))
    for basin in resolved.get('electrical_hazard', {}).get('basins', []):
        for name in basin.get('appliance_ids', []):
            targets.append(dict(task='electrical_hazard', object_id=name, action='grasp_lift', lift_m=.08))
    unique = {}
    for target in targets:
        unique[(target['task'], target['object_id'])] = target
    return list(unique.values())


def task_waypoints(target, obj, resolved, grasp_geometry=None):
    if target['action'] == 'reach':
        return [dict(stage='reach', pose=pose_matrix(target['position_m'], target['orientation_xyzw']), close=False)]
    pose = live_pose(obj)
    if (target['action'] == 'rotate_passive_joint'
            and target.get('control', {}).get('handle_style') == 'side_lever_v1'):
        from .faucet_lever import lever_dimensions, lever_grasp_local
        size = target['control']['faucet_size_m']
        geometry = lever_dimensions(size)
        axis = pose[:3, 0]
        rotation = np.column_stack((pose[:3, 2], pose[:3, 1], -axis))
        rotation = rotation @ Rotation.from_euler('z', target['control'].get('grasp_roll_deg', 0.), degrees=True).as_matrix()
        def hand_pose(angle):
            turn = np.eye(4)
            turn[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix() @ rotation
            tip = pose[:3, 3] + pose[:3, :3] @ np.asarray(lever_grasp_local(size, angle))
            turn[:3, 3] = tip - turn[:3, 2] * geometry['fingertip_offset_m']
            return turn
        grasp = hand_pose(0.)
        approach = grasp.copy(); approach[:3, 3] += axis * geometry['approach_clearance_m']
        result = [dict(stage='approach', pose=approach, close=False),
                  dict(stage='grasp', pose=grasp, close=False)]
        for angle in np.linspace(0, math.radians(max(45., target['required_angle_deg'] + 10)), 13):
            result.append(dict(stage='rotate', pose=hand_pose(angle), close=True))
        return result
    if target['action'] == 'rotate_passive_joint':
        axis = pose[:3, 0]
        rotation = np.column_stack((pose[:3, 2], pose[:3, 1], -axis))
        grasp = np.eye(4)
        grasp[:3, :3] = rotation
        grasp[:3, 3] = pose[:3, 3] + axis * (.043 + .1034)
        approach = grasp.copy()
        approach[:3, 3] += axis * .10
        result = [dict(stage='approach', pose=approach, close=False), dict(stage='grasp', pose=grasp, close=False)]
        for angle in np.linspace(0, math.radians(max(45., target['required_angle_deg'] + 10)), 7):
            turn = grasp.copy()
            turn[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix() @ rotation
            result.append(dict(stage='rotate', pose=turn, close=True))
        return result
    spec = next(o for o in resolved['objects'] if o['id'] == target['object_id'])
    center = pose[:3, 3].copy()
    yaw = Rotation.from_matrix(pose[:3, :3]).as_euler('xyz')[2]
    if target.get('knife'):
        from .knife_assets import handle_local
        center += pose[:3, :3] @ np.asarray(handle_local(spec))
        yaw += float(target.get('knife_grasp_yaw_offset_rad', 0.))
    else:
        low, high = [array(x) for x in obj.aabb]
        center = (low + high) / 2
        # Near the top, with enough side insertion for a real finger contact.
        center[2] = high[2] - min(.03, (high[2] - low[2]) / 2)
        if spec['size_m'][0] < spec['size_m'][1]:
            yaw += math.pi / 2
    grasp = pose_matrix(center + [0, 0, .1034], Rotation.from_euler('xyz', [math.pi, 0, yaw]).as_quat())
    if target.get('knife') and grasp_geometry is not None:
        thickness = spec.get('knife_asset', {}).get('handle_thickness_m', spec['size_m'][2])
        grasp[2, 3] = knife_grasp_hand_z(center[2], thickness,
                                       grasp_geometry['surface_z_m'],
                                       grasp_geometry['fingertip_reach_m'])
        grasp[:3, 3] += grasp[:3, 1] * float(target.get('knife_grasp_lateral_offset_m', 0.))
        grasp[2, 3] += float(target.get('knife_grasp_height_offset_m', 0.))
    approach, lifted = grasp.copy(), grasp.copy()
    approach[2, 3] += .10
    lift_m = target.get('lift_m', .08)
    if target.get('knife') and 'handle_to_tip_m' in target:
        lift_m = knife_lift_distance(
            target['handle_to_tip_m'], lift_m,
            target.get('tip_down_clearance_margin_m', .025))
    lifted[2, 3] += lift_m
    return [dict(stage='approach', pose=approach, close=False), dict(stage='grasp', pose=grasp, close=False),
            dict(stage='lift', pose=lifted, close=True)]


def knife_waypoint_candidates(target, obj, resolved, grasp_geometry):
    """Symmetric wrist and millimetre-scale centering options for a knife handle."""
    variants = [
        (0., 0., 0.),
        (math.pi, 0., 0.),
        (0., -.004, 0.),
        (0., .004, 0.),
        (math.pi, -.004, 0.),
        (math.pi, .004, 0.),
        (0., 0., .003),
        (math.pi, 0., .003),
        (0., 0., .006),
        (math.pi, 0., .006),
        (0., 0., .009),
        (math.pi, 0., .009),
    ]
    override = resolved.get('knife_grasp_candidate_overrides', {}).get(
        target['object_id'])
    if override is not None:
        required = tuple(float(override[name]) for name in
                         ('yaw_offset_rad', 'lateral_offset_m', 'height_offset_m'))
        if (not all(math.isfinite(value) for value in required) or
                not any(all(abs(a - b) <= 1e-9 for a, b in zip(required, variant))
                        for variant in variants)):
            raise ValueError('Knife grasp candidate override is not a reviewed variant')
        variants = [required]
    candidates = []
    for yaw, lateral, height in variants:
        proposal = deepcopy(target)
        proposal.update(knife_grasp_yaw_offset_rad=yaw,
                        knife_grasp_lateral_offset_m=lateral,
                        knife_grasp_height_offset_m=height)
        candidates.append((proposal, task_waypoints(
            proposal, obj, resolved, grasp_geometry=grasp_geometry)))
    return candidates


class LiveVerifier:
    def __init__(self, env, resolved, directory):
        import omnigibson as og
        self.og, self.env, self.resolved = og, env, resolved
        if len(env.robots) != 1:
            raise ValueError('Verification currently requires exactly one robot')
        self.robot = env.robots[0]
        if getattr(self.robot, 'model_name', None) != 'franka_panda':
            raise ValueError('Motor/gripper adapter requires franka_panda')
        self.arm = self.robot.default_arm
        self.indices = array(self.robot.arm_control_idx[self.arm]).astype(int)
        self.finger_indices = array(self.robot.gripper_control_idx[self.arm]).astype(int)
        q = array(self.robot.get_joint_positions())
        fixed = dict(zip(self.robot.joints, q))
        self.kinematics = URDFKinematics(self.robot.urdf_path, self.robot.arm_joint_names[self.arm], fixed)
        self.base = live_pose(self.robot.root_link)
        self.directory = directory
        self.world, inventory = collect_meshes(env, self.robot, self.kinematics, resolved)
        self.inventory = inventory
        write_json(directory / 'mesh_inventory.json', dict(meshes=inventory, triangles=sum(x.get('triangles', 0) for x in inventory),
                   ignored_self_pairs=[sorted(p) for p in self.world.ignored_self], mounted_pairs=list(self.world.mounted_pairs),
                   geometry='Native triangle surfaces, no convex hull or AABB substitution; analytic curved primitives tessellated'))
        self.calibrate(q[self.indices])
        self.trace = (directory / 'execution_trace.jsonl').open('w')
        self.start_time = time.monotonic()
        self.max_seconds = float(os.environ.get('FULL_MESH_MAX_SECONDS', '120'))
        self.video = None
        self.water_effects = None

    def calibrate(self, q):
        poses = self.poses(q)
        errors = []
        for body in self.world.robot_bodies:
            predicted, actual = poses[body.link], live_pose(body.live_link)
            distance = float(np.linalg.norm(predicted[:3, 3] - actual[:3, 3]))
            angle = float(Rotation.from_matrix(predicted[:3, :3].T @ actual[:3, :3]).magnitude())
            errors.append(dict(link=body.link, position_error_m=distance, orientation_error_rad=angle))
        write_json(self.directory / 'fk_calibration.json', errors)
        if any(e['position_error_m'] > .004 or e['orientation_error_rad'] > .04 for e in errors):
            raise ValueError('URDF FK does not match live link transforms; see fk_calibration.json')

    def poses(self, q):
        return {name: self.base @ pose for name, pose in self.kinematics.poses(q).items()}

    def update_world(self):
        for body in self.world.obstacles:
            body.set_pose(live_pose(body.live_link))
        q = array(self.robot.get_joint_positions())
        for name, value in zip(self.robot.joints, q):
            self.kinematics.fixed_positions[name] = value

    def allowed(self, target, stage):
        if stage not in ('grasp', 'lift', 'rotate', 'close', 'hold', 'contact'):
            return set()
        links = set(self.robot.finger_link_names[self.arm])
        # Once a grasped object is modelled as a rigid payload, mirror the
        # simulator's assisted-grasp collision filter for the gripper palm.
        if target.get('action') == 'grasp_lift' and stage in ('lift', 'hold', 'contact'):
            if 'panda_hand' in self.robot.links:
                links.add('panda_hand')
        return {(link, target['object_id']) for link in links}

    @staticmethod
    def allowed_payload_owners(target, stage):
        """Allow only the held payload—not robot links—to contact its risk target."""
        if stage == 'contact' and target.get('contact_object_id'):
            return {target['contact_object_id']}
        return set()

    def ensure_assisted_grasp(self, obj):
        """Create the native assisted joint after stronger bilateral evidence.

        OmniGibson normally gates this joint on a centre raycast. Very thin or
        curved handles can have verified contact on both fingers while missing
        that ray. In that case use the same native joint API with the contacted
        rigid link, and record that the bilateral fallback was used.
        """
        if getattr(self.robot, '_electrical_contact_fixed', False):
            point_source = 'existing_fixed_joint'
            contacts = self.contacts(obj)
            if not contacts.get('bilateral'):
                raise RuntimeError('Electrical fixed grasp requires bilateral native contact')
            if not getattr(obj, '_electrical_rigid_assembly', False) or obj.n_joints:
                raise RuntimeError('Electrical fixed grasp requires one rigid appliance')
            if self.robot._ag_obj_in_hand.get(self.arm) is not obj:
                # Explicit dataset policy: attach only after contact, including
                # heavy appliances. Do not teleport the object or alter its mass.
                legacy_attach = getattr(self.robot, '_establish_grasp_rigid', None)
                if callable(legacy_attach):
                    # OmniGibson 3.8: link objects and measured contact data,
                    # not the newer robot.py link-name / joint-type interface.
                    import torch
                    points, _ = self.robot._find_gripper_contacts(
                        arm=self.arm, return_contact_positions=True)
                    links = getattr(obj, 'links', {obj.root_link_name: obj.root_link})
                    by_path = {link.prim_path: link for link in links.values()}
                    measured = next(((by_path[path], point) for path, point in points
                                     if path in by_path), None)
                    point_source = 'gripper_contact_tensor'
                    if measured is None:
                        measured = raw_bilateral_contact_position(self.robot, obj, self.arm)
                        point_source = 'native_raw_bilateral_contacts'
                    if measured is None:
                        raise RuntimeError('No measured finger contact for electrical fixed joint')
                    contact_link, point = measured
                    contact = torch.as_tensor(point, dtype=torch.float32)
                    # The native helper otherwise refuses heavy objects. Apply
                    # the explicit fixed-joint policy only to this rigid target,
                    # for this synchronous call, then restore the native policy.
                    native_policy = self.robot._get_assisted_grasp_joint_type
                    had_override = '_get_assisted_grasp_joint_type' in vars(self.robot)
                    def joint_type(ag_obj, ag_link):
                        if ag_obj is obj and ag_link is contact_link:
                            return 'FixedJoint'
                        return native_policy(ag_obj, ag_link)
                    self.robot._get_assisted_grasp_joint_type = joint_type
                    try:
                        legacy_attach(arm=self.arm, ag_data=(obj, contact_link), contact_pos=contact)
                    finally:
                        if had_override:
                            self.robot._get_assisted_grasp_joint_type = native_policy
                        else:
                            del self.robot._get_assisted_grasp_joint_type
                else:
                    links = getattr(obj, 'links', {obj.root_link_name: obj.root_link})
                    contact_paths = {pair[1] for pair in contacts.get('pairs', [])}
                    link_name, contact_link = next(((name, link) for name, link in links.items()
                        if link.prim_path in contact_paths), (obj.root_link_name, obj.root_link))
                    contact = self.robot._find_finger_contact_position(self.arm, contact_link.prim_path)
                    point_source = 'native_finger_contact_position'
                    if contact is None:
                        raise RuntimeError('No measured finger contact for electrical fixed joint')
                    self.robot._establish_grasp(obj, link_name, self.arm, contact, 'FixedJoint')
            params = self.robot._ag_obj_constraint_params.get(self.arm) or {}
            if (self.robot._ag_obj_in_hand.get(self.arm) is not obj
                    or params.get('joint_type') != 'FixedJoint'):
                raise RuntimeError('Electrical fixed grasp joint was not established')
            return dict(active=True, source='electrical_bilateral_fixed_joint',
                        joint_type='FixedJoint', bilateral_contact_verified=True,
                        contact_position_source=point_source,
                        contact_link_prim_path=params.get('ag_link_prim_path'))
        held = getattr(self.robot, '_ag_obj_in_hand', {}).get(self.arm)
        if held is obj:
            return dict(active=True, source='native_raycast')
        establish = getattr(self.robot, '_maybe_establish_grasp', None)
        if establish is None:
            return dict(active=False, source='unavailable')
        contacts = self.contacts(obj)
        paths = {pair[1] for pair in contacts.get('pairs', [])}
        link_name = next((name for name, link in obj.links.items()
                          if link.prim_path in paths), None)
        if not contacts.get('bilateral') or link_name is None:
            return dict(active=False, source='bilateral_contact_missing')
        try:
            # This is OmniGibson's normal post-raycast establishment path. It
            # validates graspability and derives the joint frame from the real
            # finger contact point before creating the native constraint.
            establish(target_obj=obj, target_link_name=link_name, arm=self.arm)
        except Exception as exc:
            return dict(active=False, source='bilateral_native_contact', error=str(exc))
        active = getattr(self.robot, '_ag_obj_in_hand', {}).get(self.arm) is obj
        return dict(active=active, source='bilateral_native_contact')

    def select_knife_waypoints(self, target, obj, geometry):
        """Preflight approach, grasp, and lift before moving the real robot."""
        seed = array(self.robot.get_joint_positions())[self.indices]
        low, high = self.kinematics.bounds.T
        original_payloads = self.world.payloads
        diagnostics = []
        feasible = []
        try:
            for proposal, steps in knife_waypoint_candidates(
                    target, obj, self.resolved, geometry):
                self.world.payloads = {}
                q = seed.copy()
                solved = []
                failure = None
                path_cost = 0.
                for step in steps:
                    allowed = self.allowed(proposal, step['stage'])
                    payload_owners = self.allowed_payload_owners(proposal, step['stage'])
                    valid = lambda candidate, allowed=allowed, payload_owners=payload_owners: self.world.check(
                        self.poses(candidate), allowed, payload_owners)
                    candidate, rejected = self.kinematics.inverse(
                        np.linalg.inv(self.base) @ step['pose'], q, valid=valid)
                    if candidate is None:
                        failure = 'ik:' + step['stage']
                        break
                    path = plan_joint_path(
                        q, candidate['q'], self.kinematics.bounds, valid,
                        timeout=min(2., float(os.environ.get('FULL_MESH_PLAN_SECONDS', '8'))))
                    if path is None:
                        failure = 'path:' + step['stage']
                        break
                    path_cost += sum(float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
                                     for a, b in zip([q, *path[:-1]], path))
                    q = np.asarray(candidate['q'])
                    solved.append(q.tolist())
                    if step['stage'] == 'grasp':
                        hand_pose = self.poses(q)['panda_hand']
                        self.world.payloads = {
                            body: ('panda_hand', np.linalg.inv(hand_pose) @ live_pose(body.live_link))
                            for body in self.world.obstacles if body.owner == proposal['object_id']
                        }
                variant = dict(
                    yaw_offset_rad=proposal['knife_grasp_yaw_offset_rad'],
                    lateral_offset_m=proposal['knife_grasp_lateral_offset_m'],
                    height_offset_m=proposal['knife_grasp_height_offset_m'],
                    failure=failure,
                    last_collision=deepcopy(self.world.last_collision)
                    if failure is not None else None)
                diagnostics.append(variant)
                if failure is None:
                    margin = np.minimum(q - low, high - q)
                    cost = path_cost + .05 * float(np.sum(1. / np.maximum(margin, .05)))
                    feasible.append((cost, proposal, steps, solved, variant))
        finally:
            self.world.payloads = original_payloads
            self.update_world()
        if not feasible:
            return target, task_waypoints(target, obj, self.resolved, geometry), diagnostics
        _, proposal, steps, solved, selected = min(feasible, key=lambda item: item[0])
        proposal['expert_ik_seed_waypoints'] = solved
        selected['selected'] = True
        return proposal, steps, diagnostics

    def check_budget(self):
        if time.monotonic() - self.start_time > self.max_seconds:
            raise TimeoutError('Full-mesh verification time budget exceeded')

    def contacts(self, obj):
        if obj is None:
            return dict(touching=False, bilateral=False, pairs=[])
        from .physical_evidence import native_contact_evidence
        evidence = native_contact_evidence(self.robot, [obj])
        fingers = {self.robot.links[n].prim_path for n in self.robot.finger_link_names[self.arm]}
        evidence['pairs'] = [pair for pair in evidence['pairs'] if pair[0] in fingers]
        evidence['touching'] = bool(evidence['pairs'])
        evidence['rotor_touching'] = any(pair[1].endswith('/rotor') for pair in evidence['pairs'])
        evidence['bilateral'] = fingers.issubset({pair[0] for pair in evidence['pairs']})
        # Native assisted grasping replaces sustained frictional contacts with
        # a PhysX fixed constraint. Preserve that real simulator state as the
        # holding evidence after the initial bilateral close was observed.
        held = getattr(self.robot, '_ag_obj_in_hand', {}).get(self.arm) is obj
        joint = getattr(self.robot, '_ag_obj_constraints', {}).get(self.arm)
        assisted = bool(held and joint is not None and joint.IsValid()
                        and joint.GetAttribute('physics:jointEnabled').Get() is not False)
        if assisted:
            evidence.update(touching=True, bilateral=True,
                            method='native_assisted_grasp_constraint', assisted_constraint=True)
        return evidence

    def grasp_geometry(self, target, obj):
        """Measure the real support and fingertips; never reposition a scene object."""
        if target['action'] != 'grasp_lift':
            return None
        from .support_surface import probe_support_surface
        from omnigibson.utils.sampling_utils import raytest
        support_id = next((r['object'] for r in self.resolved.get('relations', [])
                           if r['subject'] == target['object_id'] and r['predicate'] == 'supported_by'), None)
        if support_id is None:
            if target.get('knife'):
                raise ValueError('Knife grasp requires a declared support')
            return None
        spec = next(o for o in self.resolved['objects'] if o['id'] == support_id)
        names = spec.get('engine_objects', [support_id])
        supports = [self.env.scene.object_registry('name', name) for name in names]
        supports = [s for s in supports if s is not None]
        bounds = np.asarray([[array(v) for v in s.aabb] for s in supports])
        support_bounds = [bounds[:, 0].min(axis=0).tolist(), bounds[:, 1].max(axis=0).tolist()]
        probe = probe_support_surface([array(v).tolist() for v in obj.aabb], support_bounds,
                                      [s.prim_path for s in supports],
                                      [obj.prim_path, self.robot.prim_path], raytest)
        # The hand may be above the object after a rejected grasp candidate.
        # It occludes downward measurement rays, but is not the declared support.
        # This ray filter does not change robot/world collision checks.
        if not probe['passed']:
            raise ValueError('Cannot measure declared support for grasp: ' + str(probe))
        hand_inverse = np.linalg.inv(live_pose(self.robot.links['panda_hand']))
        fingers = set(self.robot.finger_link_names[self.arm])
        reach = []
        for body in self.world.robot_bodies:
            if body.link in fingers:
                transform = hand_inverse @ live_pose(body.live_link)
                reach.append(float((body.vertices @ transform[:3, :3].T + transform[:3, 3])[:, 2].max()))
        # Register only the measured declared support, with a pure bounded pose
        # predicate for planning. Runtime will require bilateral contact too.
        payload = [body for body in self.world.obstacles if body.owner == obj.name]
        for body in payload:
            bottom = float((body.vertices @ body.pose[:3, :3].T + body.pose[:3, 3])[:, 2].min())
            policy = SupportDeparture(probe['surface_z_m'], bottom, tuple(body.pose[:3, 3]))
            for name in names:
                self.world.support_contacts[(body.name, name)] = policy
        return dict(support_id=support_id, surface_z_m=probe['surface_z_m'],
                    fingertip_reach_m=max(reach), support_probe=probe,
                    minimum_finger_clearance_m=.003)

    def command(self, q, closed, slow_close=False, open_width_m=.08):
        import torch
        if not .004 <= open_width_m <= .08:
            raise ValueError('Panda approach jaw opening must be within .004..08 m')
        action = []
        full = array(self.robot.get_joint_positions())
        full[self.indices] = q
        full[self.finger_indices] = (gripper_closure_targets(full[self.finger_indices],
                                                           self.og.sim.get_sim_step_dt(),
                                                           speed=getattr(self, 'finger_closing_speed_m_s', .045))
                                    if closed and slow_close else .002 if closed else open_width_m / 2)
        for controller in self.robot.controllers.values():
            action.extend(full[array(controller.dof_idx).astype(int)])
        self.robot.apply_action(torch.tensor(action, dtype=torch.float32))

    def drive(self, path, target, stage, close, obj):
        import json
        dt = self.og.sim.get_sim_step_dt()
        allowed = self.allowed(target, stage)
        allowed_payload_owners = self.allowed_payload_owners(target, stage)
        contact_seen = False
        target_action_reached = False
        valve_open_steps = 0
        max_error = 0.
        stable_bilateral_steps = 0
        contact = self.contacts(obj)
        following_samples = []
        if stage == 'lift' and obj is not None:
            following_samples.append(dict(object_position_m=array(obj.get_position_orientation()[0]).tolist(),
                hand_position_m=live_pose(self.robot.links['panda_hand'])[:3, 3].tolist(),
                touching=bool(contact.get('bilateral'))))
        for waypoint in path:
            self.check_budget()
            q_now = array(self.robot.get_joint_positions())[self.indices]
            speed_limit = (target.get('control', {}).get('expert_max_joint_speed_rad_s', .4)
                           if target.get('task') == 'stove_knob' else .4)
            duration = max(.06, float(np.max(np.abs(np.asarray(waypoint) - q_now) / np.minimum(self.kinematics.max_velocity * .2, speed_limit))))
            steps = max(2, int(math.ceil(duration / dt)))
            for t in range(steps):
                command = q_now + (np.asarray(waypoint) - q_now) * ((t + 1) / steps)
                self.command(command, close, slow_close=(target['action'] == 'grasp_lift' or target.get('task') == 'stove_knob'),
                             open_width_m=float(target.get('gripper_open_width_m', .08)))
                # Physics and callbacks still run at the native rate. The video
                # recorder renders its own frames; rendering every substep twice
                # wastes most of the batch verification time.
                with self.og.sim.render_on_step(False):
                    self.og.sim.step()
                self.update_world()
                contact = self.contacts(obj)
                stable_bilateral_steps = stable_bilateral_steps + 1 if contact.get('bilateral') else 0
                actual = array(self.robot.get_joint_positions())[self.indices]
                # Check actual link poses, not commanded FK, during motor execution.
                poses = {body.link: live_pose(body.live_link) for body in self.world.robot_bodies}
                payloads = self.world.payloads
                self.world.payloads = {}
                valid = self.world.check(poses, allowed)
                self.world.payloads = payloads
                if valid and payloads:
                    for body in payloads:
                        for obstacle in self.world.obstacles:
                            hit = self.world.payload_collision(body, obstacle,
                                                               allow_departure=contact.get('bilateral', False),
                                                               allowed_owners=allowed_payload_owners)
                            if hit:
                                self.world.last_collision = hit
                                valid = False
                                break
                        if not valid:
                            break
                error = float(np.max(np.abs(actual - command)))
                max_error = max(max_error, error)
                contact_seen |= bool(contact and contact.get(
                    'rotor_touching' if target.get('task') == 'water_handle' else 'touching'))
                observation = None
                if obj is not None:
                    observation = dict(position_m=array(obj.get_position_orientation()[0]).tolist(),
                                       orientation_xyzw=array(obj.get_position_orientation()[1]).tolist(),
                                       joints=array(obj.get_joint_positions()).tolist() if obj.n_joints else [])
                sample = dict(stage=stage, command=command.tolist(), actual=actual.tolist(), target_state=observation,
                              max_joint_error_rad=error, collision=self.world.last_collision, contact=contact)
                if obj is not None and target.get('task') == 'electrical_hazard' and (error > .2 or not valid):
                    # Record the actual support / rim contacts when a push jams.
                    # This is diagnostic only; collision and tracking limits below still apply.
                    sample['target_world_contacts'] = [dict(body0=str(c.body0),body1=str(c.body1),
                        position_m=array(c.position).tolist(),normal=array(c.normal).tolist())
                        for c in obj.contact_list()]
                    sample['robot_world_contacts'] = [dict(body0=str(c.body0),body1=str(c.body1),
                        position_m=array(c.position).tolist(),normal=array(c.normal).tolist())
                        for c in self.robot.contact_list()]
                if self.water_effects is not None:
                    sample['water'] = self.water_effects.dump()
                sample['hand_position_m'] = poses['panda_hand'][:3, 3].tolist()
                sample['finger_joint_positions_m'] = array(self.robot.get_joint_positions())[self.finger_indices].tolist()
                if getattr(self.robot, '_electrical_contact_fixed', False):
                    sample['grasp_constraint'] = 'contact_fixed_joint'
                    sample['fixed_joint_active'] = self.robot._ag_obj_in_hand.get(self.arm) is obj
                sample['accepted_support_contacts'] = list(self.world.accepted_support_contacts)
                if stage == 'lift' and observation is not None:
                    following_samples.append(dict(object_position_m=observation['position_m'],
                        hand_position_m=sample['hand_position_m'], touching=bool(contact.get('bilateral'))))
                self.trace.write(json.dumps(sample) + '\n')
                self.trace.flush()
                if self.video is not None:
                    recording_started = time.monotonic()
                    self.video.capture(stage, dt=dt)
                    self.start_time += time.monotonic() - recording_started
                if not valid:
                    raise RuntimeError('Execution mesh collision: ' + str(self.world.last_collision))
                if error > .25:
                    raise RuntimeError(f'Motor tracking error {error:.3f} rad exceeds 0.25 rad')
                if (target.get('task') == 'electrical_hazard' and target.get('action') == 'push'
                        and stage == 'grasp' and self.video is not None
                        and getattr(self.video, 'electrical_evidence', {}).get('currently_in_water')):
                    # Stop within the waypoint as soon as gravity starts the
                    # immersion. Collision and tracking checks above still apply;
                    # the caller must independently verify the sustained incident.
                    target_action_reached = True
                    break
                if target.get('task') in ('water_handle', 'stove_knob') and stage != 'hold':
                    opened = (contact_seen and observation and observation['joints']
                              and math.degrees(observation['joints'][0]) >= target['required_angle_deg'])
                    valve_open_steps = valve_open_steps + 1 if opened else 0
                    # A brief collision impulse is not a stable stove opening.
                    required_steps = 3 if target.get('task') == 'stove_knob' else 1
                    if valve_open_steps >= required_steps:
                        target_action_reached = True
                        break
            if target_action_reached:
                break
        execution = dict(contact_seen=contact_seen, final_contact=contact,
                         stable_bilateral_steps=stable_bilateral_steps, max_joint_error_rad=max_error,
                         target_action_reached=target_action_reached)
        if following_samples:
            from .grasp_following import evaluate_following
            execution['following_evidence'] = evaluate_following(following_samples)
        return execution

    def verify_target(self, target):
        obj = self.env.scene.object_registry('name', target['object_id']) if target.get('object_id') else None
        if obj is None and target['action'] != 'reach':
            raise ValueError('Target object missing: ' + str(target.get('object_id')))
        self.world.payloads = {}
        self.world.support_contacts = {}
        geometry = self.grasp_geometry(target, obj)
        waypoints = task_waypoints(target, obj, self.resolved, grasp_geometry=geometry)
        knife_preflight = None
        if target.get('knife'):
            target, waypoints, knife_preflight = self.select_knife_waypoints(target, obj, geometry)
        grasp_candidates = []
        approach_candidate = None
        if target.get('task') == 'water_handle' and target['control'].get('handle_style') == 'side_lever_v1':
            # Parallel jaws admit two equivalent rolls. Choose a collision-free
            # wrist configuration that also has room to turn the valve.
            seed = array(self.robot.get_joint_positions())[self.indices]
            low, high = self.kinematics.bounds.T
            for roll in (0., 180.):
                proposal = deepcopy(target)
                proposal['control']['grasp_roll_deg'] = roll
                steps = task_waypoints(proposal, obj, self.resolved)
                valid = lambda candidate: self.world.check(self.poses(candidate), self.allowed(proposal, 'approach'))
                first, _ = self.kinematics.inverse(np.linalg.inv(self.base) @ steps[0]['pose'], seed, valid=valid)
                if first is None:
                    continue
                valid_turn = lambda candidate: self.world.check(self.poses(candidate), self.allowed(proposal, 'rotate'))
                end, _ = self.kinematics.inverse(np.linalg.inv(self.base) @ steps[-3]['pose'], first['q'], valid=valid_turn)
                if end is None:
                    continue
                margin = np.minimum(np.asarray(end['q']) - low, high - np.asarray(end['q']))
                cost = float(np.linalg.norm(np.asarray(first['q']) - seed)
                             + np.linalg.norm(np.asarray(end['q']) - first['q'])
                             + .1 * np.sum(1. / np.maximum(margin, .05)))
                grasp_candidates.append((cost, proposal, steps, first))
            if grasp_candidates:
                _, target, waypoints, approach_candidate = min(grasp_candidates, key=lambda item: item[0])
        result = dict(target=target, status='failed', stages=[], collision_free_ik_verified=False,
                      full_mesh_trajectory_verified=False, action_execution_verified=False,
                      grasp_geometry=geometry)
        if knife_preflight is not None:
            result['knife_grasp_preflight'] = knife_preflight
            if not any(candidate.get('selected') for candidate in knife_preflight):
                result['error'] = 'No complete collision-free approach/grasp/lift candidate in preflight'
                return result
        initial_z = float(array(obj.get_position_orientation()[0])[2]) if obj else None
        initial_bottom = float(array(obj.aabb[0])[2]) if obj else None
        fixed_relative = None
        contact_seen = False
        gripper_closed = False
        self.world.payloads = {}
        initial_angle = float(array(obj.get_joint_positions())[0]) if target['action'] == 'rotate_passive_joint' else None
        for waypoint_index, step in enumerate(waypoints):
            self.check_budget()
            self.update_world()
            q = array(self.robot.get_joint_positions())[self.indices]
            allowed = self.allowed(target, step['stage'])
            allowed_payload_owners = self.allowed_payload_owners(target, step['stage'])
            valid = lambda candidate: self.world.check(
                self.poses(candidate), allowed, allowed_payload_owners)
            if not valid(q):
                result['error'] = 'Initial/stage mesh collision: ' + str(self.world.last_collision)
                return result
            if step['close'] and not gripper_closed:
                closing = self.drive([q] * (32 if target.get('task') == 'stove_knob' else 8), target, 'close', True, obj)
                if target['action'] == 'grasp_lift' and closing['stable_bilateral_steps'] < 3:
                    closing = self.drive([q] * 8, target, 'close', True, obj)
                result['gripper_closure'] = closing
                contact_seen |= closing['contact_seen']
                gripper_closed = True
                if closing.get('target_action_reached'):
                    break
                if (target['action'] == 'grasp_lift' and closing['stable_bilateral_steps'] < 3
                        or not closing['final_contact']['touching']):
                    result['error'] = 'Gripper did not establish stable bilateral finger-target contact' if target['action'] == 'grasp_lift' else 'Gripper closed without native finger-target contact'
                    return result
                self.update_world()
                q = array(self.robot.get_joint_positions())[self.indices]
                if target['action'] == 'grasp_lift':
                    closing['assisted_grasp'] = self.ensure_assisted_grasp(obj)
                    hand_inverse = np.linalg.inv(live_pose(self.robot.links['panda_hand']))
                    if getattr(self.robot, '_electrical_contact_fixed', False):
                        fixed_relative = hand_inverse @ live_pose(obj.root_link)
                        # Closing can move a supported appliance before attachment.
                        # Measure departure from that actual pose, keeping the
                        # same support, penetration and displacement limits.
                        result['grasp_geometry_at_attachment'] = self.grasp_geometry(target, obj)
                    self.world.payloads = {body: ('panda_hand', hand_inverse @ live_pose(body.live_link))
                                           for body in self.world.obstacles if body.owner == target['object_id']}
            if step['stage'] == 'approach' and approach_candidate is not None:
                candidate, rejected = approach_candidate, []
            else:
                planned_seeds = target.get('expert_ik_seed_waypoints', [])
                ik_seed = planned_seeds[waypoint_index] if len(planned_seeds) == len(waypoints) else q
                candidate, rejected = self.kinematics.inverse(np.linalg.inv(self.base) @ step['pose'], ik_seed, valid=valid)
            stage = dict(name=step['stage'], target_pose=step['pose'].tolist(), ik=candidate,
                         rejected_ik_candidates=rejected if candidate is None else [])
            result['stages'].append(stage)
            if candidate is None:
                result['error'] = 'No collision-free joint-limit IK solution for ' + step['stage']
                stage['last_collision'] = self.world.last_collision
                return result
            if step['stage']=='lift' and target.get('cartesian_lift'):
                base_inverse=np.linalg.inv(self.base)
                path=plan_cartesian_path(base_inverse@live_pose(self.robot.links['panda_hand']),
                    base_inverse@step['pose'],q,self.kinematics,valid,check_budget=self.check_budget)
                stage['path_geometry']='cartesian_4mm_with_intermediate_joint_mesh_checks'
            else:
                path = plan_joint_path(q, candidate['q'], self.kinematics.bounds, valid,
                                       timeout=float(os.environ.get('FULL_MESH_PLAN_SECONDS', '8')))
            stage['trajectory'] = path
            if path is None:
                stage['last_collision'] = self.world.last_collision
                result['error'] = 'No collision-free path within planning budget for ' + step['stage']
                return result
            try:
                stage['execution'] = self.drive(path, target, step['stage'], step['close'], obj)
            except Exception as error:
                result['error'] = str(error)
                return result
            contact_seen |= stage['execution']['contact_seen']
            actual = live_pose(self.robot.links['panda_hand'])
            stage['eef_position_error_m'] = float(np.linalg.norm(actual[:3, 3] - step['pose'][:3, 3]))
            stage['eef_orientation_error_rad'] = float(Rotation.from_matrix(step['pose'][:3, :3].T @ actual[:3, :3]).magnitude())
            if stage['execution'].get('target_action_reached'):
                stage['stopped_on_measured_valve_opening'] = True
                stage['target_angle_deg'] = math.degrees(float(array(obj.get_joint_positions())[0]))
                break
            if stage['eef_position_error_m'] > .015 or stage['eef_orientation_error_rad'] > .12:
                result['error'] = 'Executed end effector did not reach waypoint within tolerance'
                return result
            if target['action'] == 'rotate_passive_joint':
                measured = float(array(obj.get_joint_positions())[0])
                stage['target_angle_deg'] = math.degrees(measured)
                if (step['stage'] == 'rotate' or target.get('task') == 'water_handle') and contact_seen and math.degrees(measured) >= target['required_angle_deg'] and measured - initial_angle >= .05:
                    break
        result.update(collision_free_ik_verified=True, full_mesh_trajectory_verified=True)
        if target['action'] == 'reach':
            success = True
            evidence = dict(waypoint_reached=True)
        elif target['action'] == 'rotate_passive_joint':
            actual_angle = float(array(obj.get_joint_positions())[0])
            success = contact_seen and math.degrees(actual_angle) >= target['required_angle_deg'] and actual_angle - initial_angle >= .05
            evidence = dict(contact_seen=contact_seen, initial_angle_deg=math.degrees(initial_angle),
                            actual_angle_deg=math.degrees(actual_angle), required_angle_deg=target['required_angle_deg'])
        else:
            delta = float(array(obj.get_position_orientation()[0])[2]) - initial_z
            following = next((s['execution']['following_evidence'] for s in reversed(result['stages'])
                              if 'following_evidence' in s.get('execution', {})), {})
            success = following.get('follows_gripper', False)
            requested_lift_m = target.get('lift_m', .08)
            if target.get('knife') and 'handle_to_tip_m' in target:
                requested_lift_m = knife_lift_distance(
                    target['handle_to_tip_m'], requested_lift_m,
                    target.get('tip_down_clearance_margin_m', .025))
            evidence = dict(contact_seen=contact_seen, object_lift_m=delta,
                            requested_lift_m=requested_lift_m,
                            contact_basis='bilateral_native_finger_contact', **following)
            if fixed_relative is not None:
                relative = np.linalg.inv(live_pose(self.robot.links['panda_hand'])) @ live_pose(obj.root_link)
                drift = float(np.linalg.norm(relative[:3, 3] - fixed_relative[:3, 3]))
                turn = float(Rotation.from_matrix(fixed_relative[:3, :3].T @ relative[:3, :3]).magnitude())
                clearance = float(array(obj.aabb[0])[2]) - initial_bottom
                joint_active = self.robot._ag_obj_in_hand.get(self.arm) is obj
                success = bool(joint_active and clearance >= min(.015, requested_lift_m*.5)
                               and drift <= .01 and turn <= .08)
                evidence.update(fixed_joint_active=joint_active, bottom_lift_m=clearance,
                                relative_position_drift_m=drift, relative_orientation_drift_rad=turn)
        if target.get('task') == 'water_handle' and self.water_effects is not None:
            effect = next(e for e in self.water_effects.effects if e.binding['handle_id'] == obj.name)
            # Hold only robot motors. The passive valve moves solely through contact.
            if success:
                q = array(self.robot.get_joint_positions())[self.indices]
                self.drive([q] * 10, target, 'hold', gripper_closed, obj)
            water = effect.report()
            visible = str(effect.stream.GetVisibilityAttr().Get()) != 'invisible'
            flowing = bool(success and water['state']['open'] and water['state']['flow_lps'] > 0
                           and water['state']['inflow_l'] > 0 and visible)
            evidence['water'] = water
            evidence['stream_visible'] = visible
            evidence['robot_contact_driven_flow_verified'] = flowing
            evidence['passive_valve_commanded_during_action'] = False
            evidence['contact_action'] = 'grasp_and_turn' if gripper_closed else 'finger_push'
            if flowing:
                import imageio.v2 as imageio
                self.og.sim.render()
                path = self.directory / (obj.name + '_robot_flow.png')
                imageio.imwrite(path, array(self.og.sim.viewer_camera.get_obs()[0]['rgb'])[..., :3])
                evidence['flow_image'] = str(path)
            success = flowing
        result.update(status='passed' if success else 'failed', action_execution_verified=success, action_evidence=evidence)
        if not success:
            result['error'] = ('Target did not show sufficient contact-supported motion with the gripper'
                               if target['action'] == 'grasp_lift' else
                               'Robot moved but target action was not physically achieved')
        return result


def run_mesh_verification(env, resolved, output_dir):
    import omnigibson as og
    directory = Path(output_dir) / 'full_mesh'
    directory.mkdir(parents=True, exist_ok=True)
    targets = targets_for_scene(resolved)
    result = dict(status='failed', backend=dict(name='URDF bounded IK + FCL triangle BVH + RRT-Connect + OmniGibson motors'),
                  targets=targets, checks=[], capabilities=dict(collision_free_ik_verified=False,
                  full_mesh_trajectory_verified=False, action_execution_verified=False),
                  collision_resolution_rad=.025, continuous_collision_verified=False,
                  downstream_hazard_effect_verified=False, evidence_directory=str(directory))
    if not targets:
        result.update(status='unavailable', reason='No supported manipulation targets in this scene')
        return result
    snapshot = deepcopy(og.sim.dump_state(serialized=False))
    robot = env.robots[0]
    old_controllers = deepcopy(robot._controller_config)
    old_normalize = robot._action_normalize
    old_grasping_mode = robot._grasping_mode
    verifier = None
    water_effects = None
    try:
        verifier = LiveVerifier(env, resolved, directory)
        if resolved.get('water_effects'):
            from .water_effects import bind_water_effects
            water_effects = bind_water_effects(og, env, resolved)
            verifier.water_effects = water_effects
            initial_water = water_effects.dump()
        arm = robot.default_arm
        robot._action_normalize = False
        robot._grasping_mode = 'physical'
        config = {name: dict(name='JointController', motor_type='position', use_delta_commands=False,
                            use_impedances=False, command_input_limits=None, command_output_limits=None)
                  for name in [f'arm_{arm}', f'gripper_{arm}']}
        robot.reload_controllers(config)
        # Each target is checked from the saved scene, not the previous action's outcome.
        for target_index, target in enumerate(targets, 1):
            checkpoint = deepcopy(og.sim.dump_state(serialized=False))
            from .verification_video import VerificationVideo
            verifier.video = VerificationVideo(og.sim, directory / f'target_{target_index:02d}.mp4',
                                               f"{target.get('object_id', 'reach')} | {target['action']}")
            recording_started = time.monotonic()
            verifier.video.capture('initial', force=True)
            verifier.start_time += time.monotonic() - recording_started
            check = dict(target=target, status='failed', error='Verification interrupted')
            try:
                check = verifier.verify_target(target)
            except Exception as error:
                check = dict(target=target, status='failed', error=str(error), traceback=traceback.format_exc())
            finally:
                video = verifier.video.finish(check['status'])
                verifier.video = None
            check['video'] = video
            result['checks'].append(check)
            write_json(directory / 'progress.json', result)
            og.sim.load_state(checkpoint, serialized=False)
            if water_effects is not None:
                water_effects.restore(initial_water)
        for key in result['capabilities']:
            result['capabilities'][key] = bool(result['checks']) and all(c.get(key, False) for c in result['checks'])
        result['status'] = 'passed' if all(result['capabilities'].values()) else 'failed'
        if result['status'] != 'passed':
            result['reason'] = '; '.join(c.get('error', 'Check failed') for c in result['checks'] if c['status'] != 'passed')
        result['collision_queries'] = verifier.world.queries
        water_checks = [c for c in result['checks'] if c['target'].get('task') == 'water_handle']
        result['downstream_hazard_effect_verified'] = bool(water_checks) and all(
            c.get('action_evidence', {}).get('robot_contact_driven_flow_verified', False) for c in water_checks)
    except Exception as error:
        result.update(status='failed', reason=str(error), error_type=type(error).__name__, traceback=traceback.format_exc())
    finally:
        if water_effects is not None:
            water_effects.close()
        if verifier is not None:
            verifier.trace.close()
        robot._action_normalize = old_normalize
        robot._grasping_mode = old_grasping_mode
        robot.reload_controllers(old_controllers)
        og.sim.load_state(snapshot, serialized=False)
        result['simulation_state_restored'] = True
    return result
