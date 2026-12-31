"""Native scene telemetry. Environment contacts are support evidence, not collisions."""
import math
import re
from hazardtwin3d.evaluation.common import plain, validate_bounds, vector
from hazardtwin3d.evaluation.scorers.knife import quaternion

ENVIRONMENT_WORDS = {'table', 'desk', 'counter', 'countertop', 'wall', 'floor', 'ceiling',
                     'cabinet', 'shelf', 'shelves', 'shelving', 'door', 'window', 'sink', 'ground', 'groundplane'}


def environment_object(name, category):
    normalized = re.sub(r'[^a-z]+', '_', str(category).lower()).strip('_')
    singular = normalized[:-1] if normalized.endswith('s') else normalized
    if (normalized in ENVIRONMENT_WORDS or singular in ENVIRONMENT_WORDS or
            any(normalized.endswith('_'+word) or singular.endswith('_'+word) for word in ENVIRONMENT_WORDS)):
        return True
    if category and str(category).lower() not in ('object', 'unknown', 'generic', 'structure'):
        return False
    words = set(re.split(r'[^a-z]+', str(name).lower()))
    words |= {w[:-1] for w in words if w.endswith('s')}
    return bool(words & ENVIRONMENT_WORDS)


def tilt_degrees(origin, current):
    a, b, c, d = quaternion(origin)
    x, y, z, w = quaternion(current)
    rx, ry = -w*a+x*d-y*c+z*b, -w*b+x*c+y*d-z*a
    return math.degrees(math.acos(max(-1., min(1., 1-2*(rx*rx+ry*ry)))))


def native_velocity(obj, method):
    """Kinematic roots have no velocity API; preserve unavailable data as null."""
    root = getattr(obj, 'root_link', obj)
    if not callable(getattr(root, method, None)):
        return None
    return vector(plain(getattr(obj, method)()))


class SceneRecorder:
    def __init__(self, runtime):
        self.runtime = runtime
        aliases = {}
        for key, logical in runtime.objects.items():
            for name in [key, *(logical.get('engine_objects') or [])]:
                aliases[name] = (key, logical)
        self.objects = {}
        self.metadata = {}
        self.paths = {}
        for obj in runtime.env.scene.objects:
            if obj is runtime.robot:
                continue
            name = obj.name
            logical_id, logical = aliases.get(name, (name, {}))
            category = logical.get('semantic_category', getattr(obj, 'category', ''))
            self.objects[name] = obj
            self.metadata[name] = dict(logical_id=logical_id, category=category,
                environment=environment_object(name, category),
                fixed=bool(logical.get('fixed_base', getattr(obj, 'fixed_base', False))))
            for path in obj.link_prim_paths:
                self.paths[str(path)] = name
        for path in runtime.robot.link_prim_paths:
            self.paths[str(path)] = '__robot__'

    def sample(self):
        from omnigibson.controllers import IsGraspingState
        rows = {}
        for name, obj in self.objects.items():
            position, orientation = (plain(x) for x in obj.get_position_orientation())
            links = list(obj.links.values())
            reporting = bool(links and all(link.contact_reporting_enabled for link in links))
            # Root velocities and poses are recorded, including fixed scene objects.
            rows[name] = dict(object_id=name, **self.metadata[name],
                position_m=vector(position), orientation_xyzw=quaternion(orientation),
                aabb=validate_bounds(plain(obj.aabb)),
                linear_velocity_m_s=native_velocity(obj, 'get_linear_velocity'),
                angular_velocity_rad_s=native_velocity(obj, 'get_angular_velocity'),
                grasped=bool(not self.metadata[name]['fixed'] and
                    self.runtime.robot.is_grasping(candidate_obj=obj) == IsGraspingState.TRUE),
                contact_reporting=reporting, support_ids=[], broken=None,
                robot_contact=False, contact_object_ids=[],
                joint_positions=plain(obj.get_joint_positions()) if obj.n_joints else [])
        robot_links = []
        for name, link in self.runtime.robot.links.items():
            position, orientation = (plain(x) for x in link.get_position_orientation(frame='world'))
            robot_links.append(dict(link_name=name, body_path=str(link.prim_path),
                position_m=vector(position), orientation_xyzw=quaternion(orientation)))
        # Keep every native report, including multiple points for the same body pair.
        # Both bodies may report the same contact: retain provenance rather than
        # deduplicating by position and accidentally losing manifold evidence.
        contacts = []
        for obj in [*self.objects.values(), self.runtime.robot]:
            for contact in obj.contact_list():
                pa, pb = str(contact.body0), str(contact.body1)
                a, b = self.paths.get(pa), self.paths.get(pb)
                if a is None or b is None or a == b:
                    continue
                if a != '__robot__' and b != '__robot__' and rows[a]['logical_id'] == rows[b]['logical_id']:
                    continue
                position = vector(plain(contact.position))
                normal = vector(plain(contact.normal))
                # Keep environment only as support IDs, never in collision records.
                for child, parent in ((a, b), (b, a)):
                    if child == '__robot__' or parent == '__robot__':
                        continue
                    low, high = rows[child]['aabb']
                    if abs(normal[2]) >= .5 and position[2] <= (low[2]+high[2])/2 + .003:
                        if parent not in rows[child]['support_ids']:
                            rows[child]['support_ids'].append(parent)
                if any(name != '__robot__' and rows[name]['environment'] for name in (a, b)):
                    continue
                for child, other in ((a, b), (b, a)):
                    if child == '__robot__': continue
                    if other == '__robot__': rows[child]['robot_contact'] = True
                    elif other not in rows[child]['contact_object_ids']:
                        rows[child]['contact_object_ids'].append(other)
                item = dict(object_a=a, object_b=b, body_a=pa, body_b=pb,
                            position_m=position, normal=normal, reported_by=obj.name)
                impulse = getattr(contact, 'impulse', None)
                if impulse is not None:
                    value = plain(impulse)
                    if isinstance(value, (int, float)):
                        if not math.isfinite(value): raise ValueError('Nonfinite contact impulse')
                        item['impulse_n_s'] = float(value)
                    else:
                        item['impulse_n_s'] = vector(value)
                contacts.append(item)
        return {'version': 'native_scene_v1', 'objects': list(rows.values()),
                'contacts': contacts, 'robot_links': robot_links,
                'robot_links_frame': 'world',
                'contact_recording': 'all_native_reports_with_provenance',
                'environment_contacts_excluded': True}
