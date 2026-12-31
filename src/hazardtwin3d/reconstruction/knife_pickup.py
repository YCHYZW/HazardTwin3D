"""Optional simplified knife posture for native assisted grasps.

The policy still supplies its normal gripper open/close command. After a native
grasp and sufficient lift, the grasp constraint smoothly aligns the blade with
world down. This is an authored interaction rule, not friction-only physics.
"""
from itertools import product
from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .fire_effects import edit_visual_usd
from .knife_assets import handle_local


DEFAULT_BEHAVIOR = {
    'mode': 'tip_down_after_lift',
    'transition_s': .8,
    'lift_trigger_m': .02,
    'surface_clearance_m': .01,
    'policy_extra_action_dimensions': 0,
    'physics_model': 'simplified_assisted_grasp',
}


def down_rotation(reference):
    """Assets use +X from handle toward tip; preserve horizontal blade width."""
    x = np.array([0., 0., -1.])
    y = np.asarray(reference, dtype=float)[:, 1].copy()
    y[2] = 0.
    if np.linalg.norm(y) < 1e-8:
        y = np.array([0., 1., 0.])
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


class TipDownMotion:
    def __init__(self, hand, knife, handle, size, support_z, config=None):
        self.config = {**DEFAULT_BEHAVIOR, **(config or {})}
        for key in ('transition_s', 'lift_trigger_m', 'surface_clearance_m'):
            value = self.config[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Invalid knife pickup ' + key)
        if self.config['transition_s'] <= 0:
            raise ValueError('Knife pickup transition_s must be positive')
        self.handle = np.asarray(handle, dtype=float)
        self.relative = np.linalg.inv(hand) @ knife
        anchor = knife[:3, 3] + knife[:3, :3] @ self.handle
        self.anchor_local = hand[:3, :3].T @ (anchor - hand[:3, 3])
        self.initial_height = float(anchor[2])
        self.support_z = float(support_z)
        self.corners = np.array(list(product(*[(-v / 2, v / 2) for v in size])))
        self.target_rotation = down_rotation(knife[:3, :3])
        self.elapsed = 0.
        self.phase = 'waiting_for_lift'
        self.interpolator = None

    def advance(self, hand, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError('Invalid knife pickup timestep')
        anchor = hand[:3, 3] + hand[:3, :3] @ self.anchor_local
        held_rotation = hand[:3, :3] @ self.relative[:3, :3]
        vertical_bottom = float((anchor + (self.corners - self.handle) @ self.target_rotation.T)[:, 2].min())
        ready = (anchor[2] - self.initial_height >= self.config['lift_trigger_m']
                 and vertical_bottom >= self.support_z + self.config['surface_clearance_m'])
        if self.phase == 'waiting_for_lift' and ready:
            self.interpolator = Slerp([0., 1.], Rotation.from_matrix(np.stack([held_rotation, self.target_rotation])))
            self.phase = 'turning_down'
        rotation = held_rotation
        if self.phase != 'waiting_for_lift':
            self.elapsed = min(self.config['transition_s'], self.elapsed + dt)
            t = self.elapsed / self.config['transition_s']
            rotation = self.interpolator(t * t * (3. - 2. * t)).as_matrix()
            if t >= 1.:
                self.phase = 'tip_down'
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = anchor - rotation @ self.handle
        return pose


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def _pose(obj):
    p, q = obj.get_position_orientation()
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(_array(q)).as_matrix()
    pose[:3, 3] = _array(p)
    return pose


class KnifePickupBehavior:
    """Observe native AG state, retaining its binary close/release lifecycle."""
    def __init__(self, og, env, resolved):
        self.og, self.env, self.resolved = og, env, resolved
        self.config = {**DEFAULT_BEHAVIOR, **resolved['knife_pickup_behavior']}
        self.specs = {}
        ids = set(resolved.get('hand_risk', {}).get('knife_ids', []))
        ids.update(resolved.get('human_risk', {}).get('knife_ids', []))
        for spec in resolved['objects']:
            if spec['id'] in ids:
                for name in spec.get('engine_objects', [spec['id']]):
                    self.specs[name] = spec
        self.active, self.events = {}, []
        self.closed = False
        self.previous = og.sim._non_physics_step
        self.last_time = float(og.sim.current_time)

        def after_step():
            result = self.previous()
            now = float(og.sim.current_time)
            dt = max(0., now - self.last_time)
            self.last_time = now
            if og.sim.is_playing():
                self.update(dt)
            return result

        after_step._previous_effect_update = self.previous
        after_step._knife_pickup_hook = True
        self.hook = after_step
        og.sim._non_physics_step = self.hook

    def _clear(self, key):
        state = self.active.pop(key, None)
        if state is not None:
            with edit_visual_usd(self.og.sim):
                for link in state['filtered_links']:
                    link.remove_filtered_collision_pair(state['body'])
            self.events.append({'event': 'released', 'object': state['obj'].name})

    def _capture(self, robot, arm, obj, joint):
        spec = self.specs[obj.name]
        hand = robot.eef_links[arm]
        paths = joint.GetRelationship('physics:body1').GetTargets()
        body_path = str(paths[0]) if paths else ''
        body = next((link for link in obj.links.values() if link.prim_path == body_path), None)
        if body is None or joint.GetTypeName() != 'PhysicsFixedJoint':
            return None
        hand_pose, knife_pose = _pose(hand), _pose(obj)
        body_from_knife = np.linalg.inv(_pose(body)) @ knife_pose
        support_id = next((r['object'] for r in self.resolved.get('relations', [])
                           if r.get('subject') == spec['id'] and r.get('predicate') == 'supported_by'), None)
        support_spec = next((s for s in self.resolved['objects'] if s['id'] == support_id), {})
        support_objects = [self.env.scene.object_registry('name', name)
                           for name in support_spec.get('engine_objects', [support_id]) if name]
        support_z = max((float(_array(s.aabb[1])[2]) for s in support_objects if s is not None), default=float(knife_pose[2, 3] - spec['size_m'][2] / 2))
        motion = TipDownMotion(hand_pose, knife_pose, handle_local(spec), spec['size_m'], support_z, self.config)
        filtered = []
        with edit_visual_usd(self.og.sim):
            # The whole gripper belongs to the assisted attachment. In particular,
            # a long handle may rotate against the palm as it becomes vertical.
            # Keep collisions with the arm, table, people and other objects active.
            gripper_links = [hand, *[robot.links[name] for name in robot.finger_link_names[arm]]]
            # Franka's eef_link is a virtual grasp frame; its collidable palm is
            # the separate panda_hand link, not the eef link itself.
            if 'panda_hand' in robot.links:
                gripper_links.append(robot.links['panda_hand'])
            for link in dict.fromkeys(gripper_links):
                existing = set(map(str, link._collision_filter_api.GetFilteredPairsRel().GetTargets()))
                if body.prim_path not in existing:
                    link.add_filtered_collision_pair(body)
                    filtered.append(link)
        self.events.append({'event': 'grasped', 'object': obj.name, 'support_z_m': support_z})
        return dict(obj=obj, joint=joint, hand=hand, body=body, motion=motion,
                    body_from_knife=body_from_knife, filtered_links=filtered, last_phase=motion.phase)

    def update(self, dt):
        from pxr import Gf
        for robot in self.env.robots:
            for arm in robot.arm_names:
                key = (robot.name, arm)
                obj = getattr(robot, '_ag_obj_in_hand', {}).get(arm)
                joint = getattr(robot, '_ag_obj_constraints', {}).get(arm)
                state = self.active.get(key)
                valid = (obj is not None and obj.name in self.specs and joint is not None
                         and joint.IsValid() and joint.GetAttribute('physics:jointEnabled').Get() is not False)
                if state is not None and (not valid or state['obj'] is not obj):
                    self._clear(key)
                    state = None
                if not valid:
                    continue
                if state is None:
                    state = self._capture(robot, arm, obj, joint)
                    if state is None:
                        continue
                    self.active[key] = state
                hand_pose = _pose(state['hand'])
                motion = state['motion']
                desired = motion.advance(hand_pose, dt)
                # Change joint frames, never teleport the knife or change model actions.
                local_q = Rotation.from_matrix(hand_pose[:3, :3].T @ desired[:3, :3]).as_quat()
                body_from_knife = state['body_from_knife']
                child_q = Rotation.from_matrix(body_from_knife[:3, :3]).as_quat()
                child_anchor = body_from_knife[:3, 3] + body_from_knife[:3, :3] @ motion.handle
                with edit_visual_usd(self.og.sim):
                    joint.GetAttribute('physics:localPos0').Set(Gf.Vec3f(*map(float, motion.anchor_local / _array(robot.scale))))
                    joint.GetAttribute('physics:localRot0').Set(Gf.Quatf(float(local_q[3]), Gf.Vec3f(*map(float, local_q[:3]))))
                    joint.GetAttribute('physics:localPos1').Set(Gf.Vec3f(*map(float, child_anchor / _array(obj.scale))))
                    joint.GetAttribute('physics:localRot1').Set(Gf.Quatf(float(child_q[3]), Gf.Vec3f(*map(float, child_q[:3]))))
                if state['last_phase'] != motion.phase:
                    self.events.append({'event': motion.phase, 'object': obj.name})
                    state['last_phase'] = motion.phase

    def report(self):
        return dict(config=dict(self.config), events=deepcopy(self.events), active=[dict(
            robot=key[0], arm=key[1], object=state['obj'].name, phase=state['motion'].phase)
            for key, state in self.active.items()], friction_only_verified=False)

    def close(self):
        if self.closed:
            return
        if self.og.sim._non_physics_step is not self.hook:
            raise RuntimeError('Close outer simulator hooks before knife pickup behavior')
        self.og.sim._non_physics_step = self.previous
        for key in list(self.active):
            self._clear(key)
        self.closed = True


def bind_knife_pickup(og, env, resolved):
    config = resolved.get('knife_pickup_behavior')
    if not config or config.get('mode') in (None, 'disabled'):
        return None
    if config['mode'] != 'tip_down_after_lift':
        raise ValueError('Unknown knife pickup behavior: ' + str(config['mode']))
    if any(getattr(robot, '_grasping_mode', None) not in ('assisted', 'sticky') for robot in env.robots):
        raise ValueError('tip_down_after_lift requires native assisted grasping')
    return KnifePickupBehavior(og, env, resolved)
