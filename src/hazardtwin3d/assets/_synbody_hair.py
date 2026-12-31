"""Optional synthetic short hair for explicitly selected SynBody subjects.

This adds a new hairstyle; it does not recover hair missing from the source FBX.
The scalp follows the subject's skin surface, so head shape and source textures
are preserved. Coordinates and output arrays use the worker's source units.
"""
import numpy as np


def _largest_head_surface(data, skin_materials):
    """Exclude eyes and disconnected skin pieces before constructing a scalp."""
    candidates = []
    for item in data:
        points = np.asarray(item['points'], dtype=float)
        faces = np.asarray(item['triangles'], dtype=np.int64)
        head = np.asarray([region == 'head' for region in item['regions']])
        keep = np.isin(item['material'], list(skin_materials)) & head[faces].all(axis=1)
        indices = np.flatnonzero(keep)
        if not len(indices):
            continue
        parents = {}

        def root(vertex):
            vertex = int(vertex)
            parents.setdefault(vertex, vertex)
            while parents[vertex] != vertex:
                parents[vertex] = parents[parents[vertex]]
                vertex = parents[vertex]
            return vertex

        for face in faces[indices]:
            a = root(face[0])
            for vertex in face[1:]:
                parents[root(vertex)] = a
        labels = np.asarray([root(face[0]) for face in faces[indices]])
        triangles = points[faces[indices]]
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1) / 2
        for label in np.unique(labels):
            selected = indices[labels == label]
            candidates.append((float(areas[labels == label].sum()), item, selected))
    if not candidates:
        raise ValueError('Short hair requires connected head skin triangles')
    _, item, indices = max(candidates, key=lambda candidate: candidate[0])
    return item, indices


def _normalize(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def make_headwear_occlusion_test(data, headwear_materials, metric_scale=1.0):
    """Build a Blender BVH query for existing hats and headphones, in metres.

    The returned callback accepts arrays of segment starts/ends and a surface
    clearance. It never changes source geometry. Keeping this import lazy lets
    the scalp generator and its tests also run without Blender.
    """
    if not headwear_materials:
        return None
    vertices, triangles = [], []
    for item in data:
        faces = np.asarray(item['triangles'], dtype=np.int64)
        faces = faces[np.isin(item['material'], list(headwear_materials))]
        if not len(faces):
            continue
        used, remapped = np.unique(faces, return_inverse=True)
        offset = len(vertices)
        vertices.extend((np.asarray(item['points'])[used] * metric_scale).tolist())
        triangles.extend((remapped.reshape(-1, 3) + offset).tolist())
    if not triangles:
        return None
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)

    def occluded(starts, ends, clearance_m):
        result = np.zeros(len(starts), dtype=bool)
        for i, (start, end) in enumerate(zip(starts, ends)):
            a, b = Vector(start), Vector(end)
            nearest = tree.find_nearest(b, clearance_m)
            if nearest[0] is not None:
                result[i] = True
                continue
            direction = b - a
            length = direction.length
            if length > 1e-9 and tree.ray_cast(a, direction / length, length)[0] is not None:
                result[i] = True
        return result

    return occluded


def build_short_hair(data, skin_materials, head_center, material_index, seed=0,
                     metric_scale=1.0, occlusion_test=None):
    """Return ``(collect-compatible mesh, diagnostics)`` for a short hairstyle.

    Call only for an explicitly selected subject. Geometry cannot reliably tell
    hats from headphones or a deliberately bald person from a missing hairstyle.
    ``head_center`` is the rig's head-bone origin, in the same units as ``data``.
    The body faces -Y and Z is up, matching the converter's canonical FBX frame.
    """
    if not np.isfinite(metric_scale) or metric_scale <= 0:
        raise ValueError('metric_scale must be positive and finite')
    center = np.asarray(head_center, dtype=float) * metric_scale
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('head_center must contain three finite coordinates')
    item, indices = _largest_head_surface(data, skin_materials)
    faces = np.asarray(item['triangles'], dtype=np.int64)[indices]
    points = np.asarray(item['points'], dtype=float) * metric_scale
    normals = np.asarray(item['normals'], dtype=float)[indices]
    surface = points[np.unique(faces)]
    top = float(surface[:, 2].max())
    crown_height = top - center[2]
    if not .07 <= crown_height <= .24:
        raise ValueError('Cannot locate a plausible scalp above the head bone')
    upper = surface[surface[:, 2] > center[2] + .60 * crown_height]
    if len(upper) < 8:
        raise ValueError('Insufficient upper-head skin for short hair')
    low, high = np.quantile(upper, [.01, .99], axis=0)
    midpoint = (low + high) / 2
    radii = (high - low) / 2
    if np.any(radii[:2] < .025) or np.any(radii[:2] > .16):
        raise ValueError('Implausible scalp width or depth')

    def scalp_distance(position):
        z = (position[2] - center[2]) / crown_height
        x = (position[0] - midpoint[0]) / radii[0]
        y = (position[1] - midpoint[1]) / radii[1]
        front = -y / max(np.hypot(x, y), 1e-8)
        # Higher at the forehead, lower at the temples and nape. The narrow
        # central dip avoids a perfectly straight, helmet-like front edge.
        hairline = .35 + .27 * front + .10 * max(front, 0) ** 2
        hairline -= .025 * np.exp(-(x / .20) ** 2) * max(front, 0)
        height_distance = (z - hairline) * crown_height
        # Ears project beyond the upper cranium. Limit only their low lateral
        # surface; the broad skull above them must retain continuous coverage.
        ear_distance = max(radii[0] * 1.04 - abs(position[0] - midpoint[0]),
                           (z - .35) * crown_height)
        return min(height_distance, ear_distance)

    cap_positions, cap_normals, cap_roots = [], [], []
    for face, corner_normals in zip(faces, normals):
        polygon = [(points[v], _normalize(n), scalp_distance(points[v]))
                   for v, n in zip(face, corner_normals)]
        clipped = []
        for previous, current in zip(polygon[-1:] + polygon[:-1], polygon):
            p0, n0, d0 = previous
            p1, n1, d1 = current
            if (d0 >= 0) != (d1 >= 0):
                t = d0 / (d0 - d1)
                clipped.append((p0 + t * (p1 - p0), _normalize(n0 + t * (n1 - n0)), 0.))
            if d1 >= 0:
                clipped.append(current)
        for i in range(1, len(clipped) - 1):
            triangle = [clipped[0], clipped[i], clipped[i + 1]]
            positions = [p + n * (.0005 + .0020 * np.clip(distance / .008, 0, 1))
                         for p, n, distance in triangle]
            if np.linalg.norm(np.cross(positions[1] - positions[0], positions[2] - positions[0])) < 1e-12:
                continue
            cap_positions.append(positions)
            cap_normals.append([n for _, n, _ in triangle])
            cap_roots.append([p for p, _, _ in triangle])
    if len(cap_positions) < 8:
        raise ValueError('Scalp extraction produced too few triangles')
    cap_positions = np.asarray(cap_positions)
    cap_normals = np.asarray(cap_normals)
    cap_roots = np.asarray(cap_roots)
    cap_area = np.linalg.norm(np.cross(cap_positions[:, 1] - cap_positions[:, 0],
                                       cap_positions[:, 2] - cap_positions[:, 0]), axis=1) / 2
    total_area = float(cap_area.sum())
    if not .005 <= total_area <= .15:
        raise ValueError('Scalp surface area is outside the supported adult range')

    occluded_cap_triangles = occluded_fibres = 0
    if occlusion_test is not None:
        # Check vertices, edge midpoints and the face centre. This also catches
        # narrow headphone bands crossing the interior of a coarse scalp face.
        samples = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                              [.5, .5, 0], [0, .5, .5], [.5, 0, .5],
                              [1/3, 1/3, 1/3]])
        starts = np.einsum('sj,fjk->fsk', samples, cap_roots - cap_normals * .003)
        ends = np.einsum('sj,fjk->fsk', samples, cap_positions)
        blocked = occlusion_test(starts.reshape(-1, 3), ends.reshape(-1, 3), .0004)
        keep = ~np.asarray(blocked, dtype=bool).reshape(-1, len(samples)).any(axis=1)
        occluded_cap_triangles = int((~keep).sum())
        cap_positions, cap_normals, cap_area = cap_positions[keep], cap_normals[keep], cap_area[keep]
        total_area = float(cap_area.sum())
        if not len(cap_positions):
            empty = dict(points=np.empty((0, 3)), triangles=np.empty((0, 3), dtype=np.int64),
                         normals=np.empty((0, 3, 3)), uv=np.empty((0, 3, 2)),
                         material=np.empty(0, dtype=np.int32), regions=[], hand_membership=[])
            return empty, dict(method='synthetic_short', source_hair_recovered=False,
                               seed=int(seed), scalp_triangles=0, fibres=0, triangles=0,
                               scalp_area_m2=0., max_fibre_length_m=0.,
                               occluded_cap_triangles=occluded_cap_triangles,
                               occluded_fibres=0, headwear_occlusion=True,
                               reason='headwear_covers_scalp')

    rng = np.random.default_rng(seed)
    # Nine triangles per tapered three-sided fibre; reserve room for the scalp.
    count = min(9000, max(16 if occlusion_test is not None else 1000, int(total_area * 180000)),
                (120000 - len(cap_positions)) // 9)
    if count < 1:
        raise ValueError('Scalp exceeds the short-hair geometry budget')
    chosen = rng.choice(len(cap_positions), size=count, p=cap_area / total_area)
    sample = rng.random((count, 2))
    root_weight = np.sqrt(sample[:, 0])
    weights = np.stack((1 - root_weight, root_weight * (1 - sample[:, 1]),
                        root_weight * sample[:, 1]), axis=1)
    roots = np.einsum('ij,ijk->ik', weights, cap_positions[chosen])
    outward = _normalize(np.einsum('ij,ijk->ik', weights, cap_normals[chosen]))
    comb = np.broadcast_to([.10, 1., -.30], roots.shape).copy()
    tangent = _normalize(comb - (comb * outward).sum(axis=1, keepdims=True) * outward)
    # Handle the rare point whose normal is parallel to the comb direction.
    degenerate = np.linalg.norm(tangent, axis=1) < .5
    tangent[degenerate] = _normalize(np.cross(outward[degenerate], [1., 0., 0.]))
    sideways = _normalize(np.cross(tangent, outward))
    length = rng.uniform(.004, .008, (count, 1))
    root_distance = np.asarray([scalp_distance(p) for p in roots])[:, None]
    length *= .35 + .65 * np.clip(root_distance / .012, 0, 1)
    # Curved combed fibres hug the scalp instead of forming a spherical dome.
    middle = roots + tangent * length * .48 + outward * length * .26
    ends = roots + tangent * length * .96 + outward * length * .10
    radius = rng.uniform(.000075, .00013, (count, 1, 1))
    if occlusion_test is not None:
        blocked = (occlusion_test(roots, middle, .0004)
                   | occlusion_test(middle, ends, .0004)
                   | occlusion_test(roots, ends, .0004))
        keep = ~np.asarray(blocked, dtype=bool)
        occluded_fibres = int((~keep).sum())
        roots, middle, ends = roots[keep], middle[keep], ends[keep]
        sideways, outward, radius = sideways[keep], outward[keep], radius[keep]
        length = length[keep]
        count = int(keep.sum())
    angle = np.arange(3) * (2 * np.pi / 3)
    radial = (np.cos(angle)[None, :, None] * sideways[:, None, :]
              + np.sin(angle)[None, :, None] * outward[:, None, :])
    fibre_points = np.concatenate((roots[:, None, :] + radius * radial,
                                    middle[:, None, :] + radius * .65 * radial,
                                    ends[:, None, :]), axis=1)
    local_faces = np.asarray([[j, (j + 1) % 3, 3 + (j + 1) % 3] for j in range(3)]
                            + [[j, 3 + (j + 1) % 3, 3 + j] for j in range(3)]
                            + [[3 + j, 3 + (j + 1) % 3, 6] for j in range(3)])[:, ::-1]
    fibre_faces = (local_faces[None, :, :] + np.arange(count)[:, None, None] * 7).reshape(-1, 3)
    fibre_triangles = fibre_points.reshape(-1, 3)[fibre_faces]
    fibre_normals = _normalize(np.cross(fibre_triangles[:, 1] - fibre_triangles[:, 0],
                                        fibre_triangles[:, 2] - fibre_triangles[:, 0]))
    cap_count = cap_positions.size // 3
    output_points = np.concatenate((cap_positions.reshape(-1, 3), fibre_points.reshape(-1, 3)))
    output_faces = np.concatenate((np.arange(cap_count).reshape(-1, 3), fibre_faces + cap_count))
    output_normals = np.concatenate((cap_normals, np.repeat(fibre_normals[:, None, :], 3, axis=1)))
    result = dict(points=output_points / metric_scale, triangles=output_faces,
                  normals=output_normals, uv=np.zeros((len(output_faces), 3, 2)),
                  material=np.full(len(output_faces), material_index, dtype=np.int32),
                  regions=['head'] * len(output_points),
                  hand_membership=[{'left': 0., 'right': 0.} for _ in output_points])
    diagnostic = dict(method='synthetic_short', source_hair_recovered=False,
                      seed=int(seed), scalp_triangles=len(cap_positions), fibres=int(count),
                      triangles=len(output_faces), scalp_area_m2=total_area,
                      max_fibre_length_m=float(length.max()) if count else 0.,
                      headwear_occlusion=occlusion_test is not None,
                      occluded_cap_triangles=occluded_cap_triangles,
                      occluded_fibres=occluded_fibres)
    return result, diagnostic
