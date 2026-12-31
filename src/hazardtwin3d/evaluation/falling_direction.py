"""Image-grounded horizontal motion, independent of simulator imports."""
import hashlib
import numpy as np

DIRECTIONS = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1),
              'down': (0, 1), 'up-left': (-1, -1), 'up-right': (1, -1),
              'down-left': (-1, 1), 'down-right': (1, 1)}


def instruction_digest(instruction):
    return hashlib.sha256(instruction.encode('utf-8')).hexdigest()


def motion_identity(motion):
    if not motion:
        return None
    return {k: motion.get(k) for k in ('direction', 'target_id', 'camera', 'aspect',
                                      'instruction_sha256', 'resolved_sha256')}


def world_direction(center, camera, direction, aspect=16/9):
    """Invert the perspective projection Jacobian on the horizontal plane."""
    center = np.asarray(center, dtype=float)
    eye = np.asarray(camera['position_m'], dtype=float)
    forward = np.asarray(camera['target_m'], dtype=float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    offset = center - eye
    depth = np.dot(offset, forward)
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError('Falling target is behind the instruction camera')
    jacobian = np.array([(right[:2]*depth - np.dot(offset, right)*forward[:2]),
                        -aspect*(up[:2]*depth - np.dot(offset, up)*forward[:2])]) / depth**2
    vector = np.linalg.solve(jacobian, DIRECTIONS[direction])
    if not np.all(np.isfinite(vector)) or np.linalg.norm(vector) < 1e-9:
        raise ValueError('Cannot ground falling direction on the support plane')
    return vector / np.linalg.norm(vector)


def directed_regions(object_bounds, support_bounds, motion, instruction, *, tipping=False):
    if motion['instruction_sha256'] != instruction_digest(instruction):
        raise ValueError('Falling direction belongs to a different instruction')
    lo, hi = np.asarray(object_bounds, dtype=float)
    slo, shi = np.asarray(support_bounds, dtype=float)
    center, half = (lo+hi)/2, (hi-lo)/2
    d = world_direction(center, motion['camera'], motion['direction'], motion.get('aspect', 16/9))
    distances = []
    for axis in (0, 1):
        if abs(d[axis]) < 1e-9:
            continue
        overhang = .02 if tipping else half[axis] + .06
        edge = shi[axis]+overhang if d[axis] > 0 else slo[axis]-overhang
        distance = (edge-center[axis])/d[axis]
        if distance > 0:
            distances.append(distance)
    if not distances:
        raise ValueError('No elevated support exit in the instructed direction')
    goal = center[:2] + d*min(distances)
    radius = half[:2]+.08
    return [[[*map(float, goal-radius), float(lo[2]-.10)],
             [*map(float, goal+radius), float(lo[2]-.02)]]]
