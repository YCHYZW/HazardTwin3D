"""URDF kinematics, full triangle collision checks, and bounded joint-space planning.

No simulator mutations occur here. Paths are checked at a documented discrete
joint resolution; this is not a continuous-time collision certificate.
"""
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def pose_matrix(position, quaternion):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(np.asarray(quaternion)).as_matrix()
    result[:3, 3] = position
    return result


class URDFKinematics:
    def __init__(self, path, arm_names, fixed_positions=None):
        root = ET.parse(path).getroot()
        self.arm_names = list(arm_names)
        self.fixed_positions = dict(fixed_positions or {})
        self.joints = []
        self.adjacent = set()
        self.limits = {}
        self.velocity = {}
        for joint in root.findall('joint'):
            parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
            origin = joint.find('origin')
            xyz = [float(v) for v in (origin.get('xyz', '0 0 0') if origin is not None else '0 0 0').split()]
            rpy = [float(v) for v in (origin.get('rpy', '0 0 0') if origin is not None else '0 0 0').split()]
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
            transform[:3, 3] = xyz
            axis = joint.find('axis')
            axis = np.array([float(v) for v in (axis.get('xyz') if axis is not None else '1 0 0').split()])
            name = joint.get('name')
            limit = joint.find('limit')
            if name in self.arm_names:
                if limit is None:
                    raise ValueError('Missing arm joint limits: ' + name)
                self.limits[name] = [float(limit.get('lower')), float(limit.get('upper'))]
                self.velocity[name] = float(limit.get('velocity'))
            self.joints.append((name, parent, child, joint.get('type'), transform, axis))
            self.adjacent.add(frozenset((parent, child)))
        children = {j[2] for j in self.joints}
        self.roots = {link.get('name') for link in root.findall('link')} - children
        self.bounds = np.array([self.limits[n] for n in self.arm_names])
        self.max_velocity = np.array([self.velocity[n] for n in self.arm_names])

    def poses(self, q):
        values = {**self.fixed_positions, **dict(zip(self.arm_names, q))}
        poses = {name: np.eye(4) for name in self.roots}
        pending = list(self.joints)
        while pending:
            remaining = []
            for name, parent, child, kind, origin, axis in pending:
                if parent not in poses:
                    remaining.append((name, parent, child, kind, origin, axis))
                    continue
                motion = np.eye(4)
                value = values.get(name, 0.)
                if kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                elif kind == 'prismatic':
                    motion[:3, 3] = axis * value
                elif kind != 'fixed':
                    raise ValueError('Unsupported URDF joint type: ' + kind)
                poses[child] = poses[parent] @ origin @ motion
            if len(remaining) == len(pending):
                raise ValueError('Disconnected or cyclic URDF')
            pending = remaining
        return poses

    def inverse(self, target, seed, end_link='panda_hand', attempts=8, valid=None):
        low, high = self.bounds.T
        rng = np.random.default_rng(17)
        seeds = [np.clip(seed, low + 1e-7, high - 1e-7), (low + high) / 2]
        seeds.extend(rng.uniform(low, high, size=(max(0, attempts - 2), len(low))))
        candidates = []
        def residual(q):
            pose = self.poses(q)[end_link]
            return np.r_[pose[:3, 3] - target[:3, 3],
                         .2 * Rotation.from_matrix(target[:3, :3].T @ pose[:3, :3]).as_rotvec()]
        for initial in seeds:
            fit = least_squares(residual, initial, bounds=(low, high), max_nfev=160,
                                ftol=1e-7, xtol=1e-7, gtol=1e-7)
            pose = self.poses(fit.x)[end_link]
            position_error = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
            angle_error = float(Rotation.from_matrix(target[:3, :3].T @ pose[:3, :3]).magnitude())
            if position_error <= .003 and angle_error <= .04:
                candidate = dict(q=fit.x.tolist(), position_error_m=position_error, orientation_error_rad=angle_error)
                candidates.append(candidate)
                if valid is None or valid(fit.x):
                    return candidate, candidates
        return None, candidates


def interpolate(start, end, resolution=.025):
    start, end = np.asarray(start), np.asarray(end)
    count = max(1, int(np.ceil(np.max(np.abs(end - start)) / resolution)))
    return np.linspace(start, end, count + 1)


def plan_cartesian_path(start_pose, goal_pose, start_q, kinematics, valid,
                        step_m=.004, joint_resolution=.02, check_budget=None):
    """Small Cartesian IK steps with full-mesh checks between joint samples.

    This plans robot joints only. Native execution must still verify motor
    tracking, bilateral grasp contact and actual object following.
    """
    from scipy.spatial.transform import Slerp
    start_pose=np.asarray(start_pose);goal_pose=np.asarray(goal_pose)
    q=np.asarray(start_q,dtype=float)
    if not valid(q):return None
    distance=float(np.linalg.norm(goal_pose[:3,3]-start_pose[:3,3]))
    angle=float(Rotation.from_matrix(start_pose[:3,:3].T@goal_pose[:3,:3]).magnitude())
    count=max(1,int(np.ceil(distance/step_m)),int(np.ceil(angle/.025)))
    rotation=Slerp([0,1],Rotation.from_matrix([start_pose[:3,:3],goal_pose[:3,:3]]))
    path=[q.tolist()]
    for alpha in np.linspace(0,1,count+1)[1:]:
        if check_budget is not None:check_budget()
        pose=np.eye(4);pose[:3,3]=(1-alpha)*start_pose[:3,3]+alpha*goal_pose[:3,3]
        pose[:3,:3]=rotation(alpha).as_matrix()
        solution,_=kinematics.inverse(pose,q,attempts=3,valid=valid)
        if solution is None:return None
        next_q=np.asarray(solution['q'])
        # Reject IK branch jumps; a small Cartesian lift must not become a
        # distant joint-space detour between adjacent contact poses.
        if np.max(np.abs(next_q-q))>.20:return None
        subdivisions=max(1,int(np.ceil(np.max(np.abs(next_q-q))/joint_resolution)))
        segment=np.linspace(q,next_q,subdivisions+1)[1:]
        if any(not valid(sample) for sample in segment):return None
        path.extend(sample.tolist() for sample in segment);q=next_q
    return path


def plan_joint_path(start, goal, bounds, valid, timeout=10., resolution=.025, seed=0):
    """RRT-Connect with every edge sampled, including the direct-path shortcut."""
    start, goal, bounds = np.asarray(start), np.asarray(goal), np.asarray(bounds)
    deadline = time.monotonic() + timeout
    def edge(a, b):
        for q in interpolate(a, b, resolution):
            if time.monotonic() > deadline or not valid(q):
                return False
        return True
    if not valid(start) or not valid(goal):
        return None
    if edge(start, goal):
        return interpolate(start, goal, resolution).tolist()
    rng = np.random.default_rng(seed)
    trees = [([start], [-1]), ([goal], [-1])]
    def extend(tree, target):
        points, parents = tree
        near = int(np.argmin([np.linalg.norm(q - target) for q in points]))
        delta = target - points[near]
        new = points[near] + delta * min(1., .25 / max(np.linalg.norm(delta), 1e-12))
        if not edge(points[near], new):
            return None, False
        points.append(new)
        parents.append(near)
        return len(points) - 1, bool(np.linalg.norm(new - target) < 1e-7)
    def branch(tree, index):
        result = []
        while index >= 0:
            result.append(tree[0][index])
            index = tree[1][index]
        return result[::-1]
    swap = 0
    while time.monotonic() < deadline:
        a, b = trees[swap], trees[1 - swap]
        sample = b[0][0] if rng.random() < .15 else rng.uniform(bounds[:, 0], bounds[:, 1])
        ai, _ = extend(a, sample)
        if ai is not None:
            while time.monotonic() < deadline:
                bi, reached = extend(b, a[0][ai])
                if bi is None:
                    break
                if reached:
                    left, right = branch(a, ai), branch(b, bi)
                    route = left + right[-2::-1]
                    if swap:
                        route.reverse()
                    dense = [route[0]]
                    for x, y in zip(route, route[1:]):
                        dense.extend(interpolate(x, y, resolution)[1:])
                    return np.asarray(dense).tolist()
        swap = 1 - swap
    return None


class TriangleBody:
    def __init__(self, name, link, vertices, faces, transform=None, owner=None):
        import fcl
        self.name, self.link, self.owner = name, link, owner
        self.vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)
        if not len(faces) or not np.isfinite(self.vertices).all():
            raise ValueError('Empty/nonfinite mesh: ' + name)
        import trimesh
        self.mesh = trimesh.Trimesh(vertices=self.vertices, faces=faces, process=False)
        self.solid = self.mesh.is_watertight
        self.bounds = np.array([self.vertices.min(0), self.vertices.max(0)])
        self.corners = np.array([[x,y,z] for x in self.bounds[:,0] for y in self.bounds[:,1] for z in self.bounds[:,2]])
        self.representatives = np.array([part.vertices[0] for part in self.mesh.split(only_watertight=False)])
        self.triangles = len(faces)
        self.geometry = fcl.BVHModel()
        self.geometry.beginModel(len(self.vertices), len(faces))
        self.geometry.addSubModel(self.vertices, faces)
        self.geometry.endModel()
        self.object = fcl.CollisionObject(self.geometry)
        self.set_pose(np.eye(4) if transform is None else transform)

    def set_pose(self, pose):
        import fcl
        self.pose = np.asarray(pose)
        world_corners = self.corners @ pose[:3, :3].T + pose[:3, 3]
        self.world_bounds = np.array([world_corners.min(0), world_corners.max(0)])
        self.object.setTransform(fcl.Transform(np.ascontiguousarray(pose[:3, :3]), np.ascontiguousarray(pose[:3, 3])))


def collision_pair(a, b):
    import fcl
    if np.any(a.world_bounds[1] < b.world_bounds[0]) or np.any(b.world_bounds[1] < a.world_bounds[0]):
        return None
    result = fcl.CollisionResult()
    fcl.collide(a.object, b.object, fcl.CollisionRequest(num_max_contacts=1, enable_contact=True), result)
    if result.is_collision:
        contact = result.contacts[0] if result.contacts else None
        return dict(a=a.name, b=b.name, position_m=contact.pos.tolist() if contact is not None else None)
    # Surface intersection alone misses a closed solid completely containing a link.
    for outer, inner in ((a,b), (b,a)):
        if not outer.solid:
            continue
        world_points = inner.representatives @ inner.pose[:3,:3].T + inner.pose[:3,3]
        points = (world_points - outer.pose[:3,3]) @ outer.pose[:3,:3]
        mask = np.all((points > outer.bounds[0] + 1e-8) & (points < outer.bounds[1] - 1e-8), axis=1)
        if mask.any() and outer.mesh.contains(points[mask]).any():
            return dict(a=a.name, b=b.name, kind='solid_containment', position_m=None)
    return None


class MeshWorld:
    def __init__(self, robot_bodies, obstacles, ignored_self=(), mounted_pairs=()):
        self.robot_bodies, self.obstacles = robot_bodies, obstacles
        self.ignored_self = set(ignored_self)
        self.mounted_pairs = set(mounted_pairs)
        self.last_collision = None
        self.queries = 0
        self.payloads = {}
        self.support_contacts = {}
        self.accepted_support_contacts = []

    def payload_collision(self, payload, obstacle, allow_departure=True, allowed_owners=()):
        if obstacle.owner == payload.owner:
            return None
        if obstacle.owner in set(allowed_owners):
            return None
        hit = collision_pair(payload, obstacle)
        policy = self.support_contacts.get((payload.name, obstacle.owner))
        if hit and allow_departure and policy is not None and policy.allows(payload):
            self.accepted_support_contacts.append(dict(
                payload=payload.name, support=obstacle.name,
                basis='measured_initial_support_departure', tolerance_m=policy.tolerance))
            return None
        if hit and policy is not None:
            hit['support_departure_evidence'] = policy.evidence(payload)
            hit['support_departure_allowed_by_contact'] = bool(allow_departure)
        return hit

    def check(self, link_poses, allowed_contacts=(), allowed_payload_owners=()):
        self.queries += 1
        allowed = set(allowed_contacts)
        self.last_collision = None
        self.accepted_support_contacts = []
        for body in self.robot_bodies:
            body.set_pose(link_poses[body.link])
        for body, (parent, offset) in self.payloads.items():
            body.set_pose(link_poses[parent] @ offset)
        for i, a in enumerate(self.robot_bodies):
            for b in self.robot_bodies[i + 1:]:
                if a.link == b.link or frozenset((a.link, b.link)) in self.ignored_self:
                    continue
                hit = collision_pair(a, b)
                if hit:
                    self.last_collision = hit
                    return False
            for b in self.obstacles:
                if (a.link, b.owner) in self.mounted_pairs or (a.link, b.owner) in allowed:
                    continue
                hit = collision_pair(a, b)
                if hit:
                    self.last_collision = hit
                    return False
        for payload in self.payloads:
            for obstacle in self.obstacles:
                hit = self.payload_collision(payload, obstacle,
                                             allowed_owners=allowed_payload_owners)
                if hit:
                    self.last_collision = hit
                    return False
        return True
