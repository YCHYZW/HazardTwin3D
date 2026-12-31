"""Geometry metadata for existing knife meshes in the task coordinate frame."""
import math
from pathlib import Path


def handle_local(knife):
    return list(knife.get('knife_asset', {}).get('handle_local_m',
                [-.31 * knife['size_m'][0], 0., 0.]))


def handle_width(knife):
    return knife.get('knife_asset', {}).get('handle_width_m', .64 * knife['size_m'][1])


def calibrated_blade_geometry(knife, collision_points):
    """Bind the semantic blade mapping to the loaded PhysX collision hull.

    Authored cutting-edge segments do not necessarily reach a native mesh's
    foremost collision vertex.  Planning toward an edge endpoint can therefore
    make an unrelated hull corner contact first and then fail the edge-distance
    check.  The collision point furthest from the calibrated handle is the
    physical tip.  Directing motion from the handle toward that point also
    guarantees that no collision vertex projects further along the insertion
    axis (Cauchy-Schwarz), while a degenerate edge admits only contacts within
    the existing tolerance of that tip.
    """
    asset = knife.get('knife_asset', {})
    edges = asset.get('blade_edges_m')
    if not edges:
        from .hand_geometry import blade_edges
        edges = blade_edges(knife['size_m'])
    handle = handle_local(knife)
    vectors = [handle, *[point for edge in edges for point in edge], *collision_points]
    if (not collision_points or any(len(v) != 3 or not all(math.isfinite(x) for x in v)
                                    for v in vectors)):
        raise ValueError('Knife collision-tip calibration requires finite 3D geometry')
    mapped_points = [point for edge in edges for point in edge]
    mapped_tip = max(mapped_points, key=lambda p: sum((p[i]-handle[i])**2 for i in range(3)))
    mapped_delta = [mapped_tip[i]-handle[i] for i in range(3)]
    mapped_length = math.sqrt(sum(v*v for v in mapped_delta))
    if mapped_length <= 0:
        raise ValueError('Knife mapped blade tip must differ from its handle')
    mapped_axis = [v/mapped_length for v in mapped_delta]
    physical_tip = max(collision_points,
                       key=lambda p: sum((p[i]-handle[i])**2 for i in range(3)))
    physical_delta = [physical_tip[i]-handle[i] for i in range(3)]
    physical_length = math.sqrt(sum(v*v for v in physical_delta))
    if physical_length <= 0:
        raise ValueError('Knife physical blade tip must differ from its handle')
    axis = [v/physical_length for v in physical_delta]
    alignment = sum(a*b for a,b in zip(mapped_axis, axis))
    if alignment < math.cos(math.radians(45)):
        raise ValueError('Knife collision hull tip is inconsistent with its mapped blade direction')
    projections = [sum((p[i]-handle[i])*axis[i] for i in range(3)) for p in collision_points]
    lead = max(projections) - physical_length
    if lead > 1e-6:
        raise ValueError('Knife collision geometry leads its calibrated physical tip')

    def segment_distance(point, edge):
        a,b = edge
        delta = [b[i]-a[i] for i in range(3)]
        denominator = sum(v*v for v in delta)
        fraction = (max(0., min(1., sum((point[i]-a[i])*delta[i] for i in range(3))
                                      / denominator)) if denominator else 0.)
        closest = [a[i]+fraction*delta[i] for i in range(3)]
        return math.dist(point, closest)

    tip_edge_offset = min(segment_distance(physical_tip, edge) for edge in edges)
    contact_edges = [[list(a), list(b)] for a,b in edges]
    contact_edges.append([list(physical_tip), list(physical_tip)])
    return dict(physical_tip_local_m=list(physical_tip), blade_axis_local=axis,
                mapped_tip_local_m=list(mapped_tip), mapped_blade_edges_m=contact_edges[:-1],
                contact_edges_m=contact_edges, handle_to_tip_m=physical_length,
                mapped_tip_alignment_cosine=alignment,
                physical_tip_to_mapped_edge_m=tip_edge_offset,
                collision_tip_lead_m=max(0., lead),
                source='loaded_physx_collision_hull')


def runtime_blade_geometry(knife_object, knife):
    """Calibrate against the one-piece knife collider loaded by OmniGibson."""
    if len(knife_object.links) != 1:
        raise ValueError('Knife collision-tip calibration requires exactly one rigid link')
    link = next(iter(knife_object.links.values()))
    points = link.collision_boundary_points_local
    if points is None or len(points) == 0:
        raise ValueError('Knife has no loaded collision boundary points')
    return calibrated_blade_geometry(knife, points.detach().cpu().tolist())


def rotate_local(vector, quaternion):
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx, ty, tz = 2*(y*vz-z*vy), 2*(z*vx-x*vz), 2*(x*vy-y*vx)
    return [vx+w*tx+y*tz-z*ty, vy+w*ty+z*tx-x*tz, vz+w*tz+x*ty-y*tx]


def resting_plane_is_horizontal(knife):
    """Compare a calibrated support-plane normal, not an arbitrary mesh frame.

    Curved handles can support a blade at a small roll angle. A native asset
    may supply a measured resting normal; procedural knives retain local +Z.
    Support contact and stability are checked independently by the runtime.
    """
    asset = knife.get('knife_asset', {})
    if 'support_normal_local' not in asset:
        # Older converted assets do not have a calibrated resting normal. Their
        # curved handles can settle with a harmless roll, so local +Z is not a
        # valid flatness proxy. Require the mapped handle-to-tip axis to remain
        # horizontal; runtime support rays independently prove stable contact.
        axis = asset.get('blade_axis_local', [1., 0., 0.])
        if (len(axis) != 3 or not all(math.isfinite(v) for v in axis)
                or abs(sum(v*v for v in axis)-1.) > 1e-5):
            raise ValueError('Invalid calibrated knife blade axis')
        return abs(rotate_local(axis, knife['orientation_xyzw'])[2]) <= math.sin(math.radians(5))
    normal = asset['support_normal_local']
    if (len(normal) != 3 or not all(math.isfinite(v) for v in normal)
            or abs(sum(v*v for v in normal)-1.) > 1e-5
            or normal[2] < math.cos(math.radians(35))):
        raise ValueError('Invalid calibrated knife support normal')
    return rotate_local(normal, knife['orientation_xyzw'])[2] >= math.cos(math.radians(5))


def prepare_knife_asset(config, obj):
    asset = obj.get('knife_asset')
    if not asset:
        return False
    path = Path(asset['usd_path'])
    if not path.is_file():
        raise FileNotFoundError(path)
    if 'size_m' in asset and any(abs(a-b) > 1e-6 for a,b in zip(obj['size_m'],asset['size_m'])):
        raise ValueError('Knife mesh dimensions changed without updating its calibrated geometry')
    edges = asset.get('blade_edges_m', [])
    vectors = [asset.get('handle_local_m', []), *[point for edge in edges for point in edge]]
    if not edges or any(len(edge) != 2 for edge in edges) or any(
            len(v) != 3 or not all(math.isfinite(x) for x in v) for v in vectors):
        raise ValueError('Existing knife requires finite local handle and blade-edge geometry')
    if not 0 < handle_width(obj) <= .075:
        raise ValueError('Knife handle does not fit the configured gripper')
    config.clear()
    config.update(type='USDObject', name=obj['id'], usd_path=str(path),
                  category=obj['semantic_category'], position=obj['position_m'],
                  orientation=obj['orientation_xyzw'], fixed_base=False,
                  visual_only=False, include_default_states=True, abilities={})
    return True
