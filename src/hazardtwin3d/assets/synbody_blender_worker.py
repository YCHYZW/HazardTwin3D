#!/usr/bin/env python3
"""Evaluate a SynBody FBX rig and export three static, textured USD variants.

Run through convert_synbody_assets.py. Requires Blender 4.2+ (or its bpy wheel).
No source files are modified. Embedded FBX images are copied into the output.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _synbody_usd import VERSION, write_usd


def is_skin_material(material_name, image_name='', image_path=''):
    """FBX image datablock names may be generic; retain source identity too."""
    labels = [material_name, image_name,
              image_path.replace('\\', '/').rsplit('/', 1)[-1]]
    return any(re.search(r'(^|[^a-z0-9])(people|skin)([^a-z0-9]|$)',
                         label.lower()) for label in labels)


def main():
    import bpy
    import bmesh
    from mathutils import Vector, Matrix
    import numpy as np

    argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    args = parser.parse_args(argv)
    request = json.loads(Path(args.request).read_text())
    source, output = Path(request['source']), Path(request['output'])
    options = request.get('conversion_options', {'hair_mode': 'source'})
    hair_mode = options['hair_mode']
    if hair_mode not in {'source', 'short'}:
        raise ValueError('Unsupported hair mode: ' + str(hair_mode))
    textures = output / 'textures'
    textures.mkdir(exist_ok=True)

    def status(message):
        (output / 'stage.txt').write_text(message)
        print(message, flush=True)

    status('Importing FBX and extracting embedded textures')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.import_scene.fbx.get_rna_type()
    except (AttributeError, RuntimeError):
        bpy.ops.preferences.addon_enable(module='io_scene_fbx')
    bpy.ops.import_scene.fbx(filepath=str(source), use_anim=False,
        use_image_search=False, automatic_bone_orientation=False, ignore_leaf_bones=False)
    rigs = [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE']
    if len(rigs) != 1:
        raise ValueError(f'Expected one SynBody armature, found {len(rigs)}')
    rig = rigs[0]
    names = {bone.name.split(':')[-1]: bone.name for bone in rig.data.bones}
    required = {'pelvis', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow',
                'right_elbow', 'left_wrist', 'right_wrist', 'left_middle3', 'right_middle3'}
    if not required <= names.keys():
        raise ValueError('Unsupported rig; missing bones: ' + str(sorted(required-names.keys())))
    originals = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not originals:
        raise ValueError('FBX contains no meshes')
    for obj in originals:
        if not obj.data.uv_layers:
            raise ValueError('Missing UVs: ' + obj.name)

    copied_images = {}

    def copy_image(image):
        if image.name in copied_images:
            return copied_images[image.name]
        stem = hashlib.sha256(image.name.encode()).hexdigest()[:12]
        # Preserve embedded encoded image bytes when available. Saving through
        # render/color-management would alter albedo and normal-map values.
        packed = image.packed_file
        if packed:
            data = bytes(packed.data)
            suffix = '.png' if data.startswith(b'\x89PNG') else '.jpg' if data.startswith(b'\xff\xd8') else None
            if suffix is None:
                raise ValueError('Unsupported embedded image encoding: ' + image.name)
            path = textures / (stem + suffix)
            path.write_bytes(data)
        else:
            candidates = [Path(bpy.path.abspath(image.filepath)),
                          source.parent / 'textures' / image.filepath.replace('\\', '/').split('/')[-1]]
            original = next((p for p in candidates if p.is_file()), None)
            if original is None:
                raise ValueError('Missing required image: ' + image.name)
            import shutil
            path = textures / (stem + original.suffix.lower())
            shutil.copyfile(original, path)
        relative = path.relative_to(output).as_posix()
        copied_images[image.name] = relative
        return relative

    def image_for(socket):
        if socket is None or not socket.is_linked:
            return None
        pending = [link.from_node for link in socket.links]
        visited = set()
        images = []
        while pending:
            node = pending.pop()
            if node.name in visited:
                continue
            visited.add(node.name)
            if node.type == 'TEX_IMAGE' and node.image:
                images.append(node.image)
            else:
                pending.extend(link.from_node for inp in node.inputs for link in inp.links)
        if len({image.name for image in images}) > 1:
            raise ValueError('Multi-image material graph needs baking: ' + socket.name)
        return images[0] if images else None

    materials = []
    material_ids = {}
    skin_materials = set()
    for obj in originals:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None:
                raise ValueError('Unbound material slot: ' + obj.name)
            if mat.name in material_ids:
                continue
            nodes = mat.node_tree.nodes if mat.use_nodes else []
            bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf is None:
                raise ValueError('Unsupported material; expected Principled BSDF: ' + mat.name)
            maps = {}
            base = image_for(bsdf.inputs.get('Base Color'))
            skin = is_skin_material(mat.name, base.name if base else '',
                                    base.filepath if base else '')
            for socket, semantic in [('Base Color', 'base_color'), ('Normal', 'normal'), ('Roughness', 'roughness')]:
                image = image_for(bsdf.inputs.get(socket))
                if image:
                    maps[semantic] = copy_image(image)
            color = list(bsdf.inputs['Base Color'].default_value)
            record = dict(name=mat.name, color=color,
                          roughness=float(bsdf.inputs['Roughness'].default_value),
                          metallic=float(bsdf.inputs['Metallic'].default_value), textures=maps,
                          alpha_cutout=bool(bsdf.inputs['Alpha'].is_linked), skin=skin)
            if record['alpha_cutout']:
                opacity = image_for(bsdf.inputs['Alpha'])
                if opacity is None:
                    raise ValueError('Unsupported procedural opacity; bake first: ' + mat.name)
                maps['opacity'] = copy_image(opacity)
                record['opacity_channel'] = 'alpha' if any(link.from_socket.name=='Alpha'
                    for link in bsdf.inputs['Alpha'].links) else 'rgb'
            if skin:
                skin_materials.add(len(materials))
            material_ids[mat.name] = len(materials)
            materials.append(record)
    if not skin_materials:
        raise ValueError('Cannot identify the People/skin material; refusing to extract clothing as hands. '
                         'Imported materials: ' + ', '.join(material_ids))

    def canonical(name):
        name = name.split(':')[-1]
        if name in {'root', 'pelvis'}: return 'pelvis'
        if name.startswith(('spine', 'neck')) or name.endswith('collar'): return 'torso'
        if name in {'head', 'jaw', 'left_eye_smplhf', 'right_eye_smplhf'}: return 'head'
        return name

    def collect():
        depsgraph = bpy.context.evaluated_depsgraph_get()
        data = []
        for obj in originals:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            try:
                mesh.calc_loop_triangles()
                transform = evaluated.matrix_world
                normal_matrix = transform.to_3x3().inverted().transposed()
                points = np.array([tuple(transform @ v.co) for v in mesh.vertices], dtype=np.float64)
                groups = {g.index: g.name.split(':')[-1] for g in obj.vertex_groups}
                regions, hand_membership = [], []
                for vertex in mesh.vertices:
                    weights = [(groups[g.group], g.weight) for g in vertex.groups
                               if g.group in groups and groups[g.group] in names]
                    if not weights:
                        raise ValueError('Missing skinning region weights: ' + obj.name)
                    regions.append(canonical(max(weights, key=lambda p:p[1])[0]))
                    hand_membership.append({side:sum(w for name,w in weights if
                        name == side+'_wrist' or name.startswith(tuple(side+'_'+finger for finger in
                        ('thumb', 'index', 'middle', 'ring', 'pinky')))) for side in ('left', 'right')})
                tri = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
                loops = [i for t in mesh.loop_triangles for i in t.loops]
                normals = np.array([tuple((normal_matrix @ mesh.corner_normals[i].vector).normalized())
                                    for i in loops], dtype=np.float64).reshape((-1,3,3))
                uv = np.array([tuple(mesh.uv_layers.active.data[i].uv) for i in loops],
                              dtype=np.float64).reshape((-1,3,2))
                mids = np.array([material_ids[obj.material_slots[t.material_index].material.name]
                                 for t in mesh.loop_triangles], dtype=np.int32)
                data.append(dict(points=points, triangles=tri, normals=normals, uv=uv,
                                 material=mids, regions=regions, hand_membership=hand_membership))
            finally:
                evaluated.to_mesh_clear()
        return data

    def bone_point(name, tail=False):
        bone = rig.pose.bones[names[name]]
        return rig.matrix_world @ (bone.tail if tail else bone.head)

    # The FBX importer applies declared file units. Correct only unambiguous
    # centimeter/millimeter residuals, never normalize every subject to one body.
    rest = collect()
    all_points = np.concatenate([d['points'] for d in rest])
    raw_height = float(np.ptp(all_points[:,2]))
    metric_scale = 1. if 1.2 <= raw_height <= 2.3 else .01 if 120 <= raw_height <= 230 else .001 if 1200 <= raw_height <= 2300 else None
    if metric_scale is None:
        raise ValueError(f'Implausible body height {raw_height}; check FBX unit/up-axis conversion')
    variants = []

    def emit(kind, data, transform, landmarks, pose, extra_visuals=None):
        status('Authoring '+kind+': visuals, per-region hulls, surface mapping')
        meshes, regional = [], defaultdict(list)
        surface_points, surface_faces, surface_regions, surface_materials = [], [], [], []
        region_names = []
        for d in data:
            points = np.array([tuple(transform @ Vector(p)) for p in d['points']])
            normal_rotation = transform.to_3x3().inverted().transposed()
            normals = np.array([[tuple((normal_rotation @ Vector(n)).normalized()) for n in face]
                                for face in d['normals']])
            face_regions = [Counter(d['regions'][int(i)] for i in face).most_common(1)[0][0]
                            for face in d['triangles']]
            for mid in sorted(set(d['material'].tolist())):
                mask = d['material'] == mid
                triangles = d['triangles'][mask]
                if not len(triangles): continue
                used, remapped = np.unique(triangles, return_inverse=True)
                local_points = points[used]
                faces = remapped.reshape((-1,3))
                meshes.append(dict(points=local_points.tolist(), triangles=faces.tolist(),
                    normals=normals[mask].reshape((-1,3)).tolist(),
                    uv=d['uv'][mask].reshape((-1,2)).tolist(), material=int(mid)))
                offset = sum(len(p) for p in surface_points)
                surface_points.append(local_points)
                surface_faces.extend((faces + offset).tolist())
                surface_materials.extend([int(mid)] * len(faces))
                for idx in np.flatnonzero(mask):
                    region = face_regions[idx]
                    if region not in region_names: region_names.append(region)
                    surface_regions.append(region_names.index(region))
                    regional[region].extend(points[d['triangles'][idx]].tolist())
        colliders = []
        for region, coordinates in sorted(regional.items()):
            coordinates = np.unique(np.asarray(coordinates), axis=0)
            if len(coordinates) < 4: continue
            if len(coordinates) > 512:
                extremes = np.unique(np.concatenate([coordinates.argmin(axis=0), coordinates.argmax(axis=0)]))
                selection = np.unique(np.concatenate([extremes, np.linspace(0,len(coordinates)-1,506,dtype=int)]))
                coordinates = coordinates[selection]
            bm = bmesh.new()
            try:
                vertices = [bm.verts.new(p) for p in coordinates]
                bmesh.ops.convex_hull(bm, input=vertices, use_existing_faces=False)
                bmesh.ops.triangulate(bm, faces=list(bm.faces))
                bm.verts.ensure_lookup_table(); bm.verts.index_update()
                faces = [[v.index for v in face.verts] for face in bm.faces]
                if faces:
                    colliders.append(dict(region=region,points=[tuple(v.co) for v in bm.verts],triangles=faces))
            finally:
                bm.free()
        if len(colliders) < (10 if kind == 'body' else 5):
            raise ValueError('Insufficient regional colliders: ' + kind)
        points = np.concatenate(surface_points)
        lo, hi = points.min(axis=0), points.max(axis=0)
        center = (lo + hi) / 2
        # Supplemental hair is visual geometry only. Keep the source body frame,
        # nominal size, collision proxies and contact-surface arrays unchanged:
        # existing scenes cache their scale, landmarks and material index tables.
        for d in extra_visuals or ():
            extra_points = np.array([tuple(transform @ Vector(p)) for p in d['points']])
            normal_rotation = transform.to_3x3().inverted().transposed()
            extra_normals = np.array([[tuple((normal_rotation @ Vector(n)).normalized())
                                       for n in face] for face in d['normals']])
            for mid in sorted(set(d['material'].tolist())):
                mask = d['material'] == mid
                triangles = d['triangles'][mask]
                if not len(triangles):
                    continue
                used, remapped = np.unique(triangles, return_inverse=True)
                meshes.append(dict(points=extra_points[used].tolist(),
                    triangles=remapped.reshape((-1,3)).tolist(),
                    normals=extra_normals[mask].reshape((-1,3)).tolist(),
                    uv=d['uv'][mask].reshape((-1,2)).tolist(), material=int(mid)))
        visual_points = np.concatenate([np.asarray(mesh['points']) for mesh in meshes])
        visual_lo, visual_hi = visual_points.min(axis=0), visual_points.max(axis=0)
        for mesh in meshes: mesh['points'] = (np.asarray(mesh['points']) - center).tolist()
        for collider in colliders: collider['points'] = (np.asarray(collider['points']) - center).tolist()
        filename = kind + '.usda'
        write_usd(output / filename, meshes, materials, colliders)
        surface = kind + '_surface.npz'
        np.savez_compressed(output / surface, points=(points-center).astype(np.float32),
            triangles=np.asarray(surface_faces,dtype=np.int32),
            regions=np.asarray(surface_regions,dtype=np.int16),
            materials=np.asarray(surface_materials,dtype=np.int16))
        local_landmarks = {name:(np.asarray(tuple(transform @ Vector(value))) - center).tolist()
                           for name,value in landmarks.items()}
        variants.append(dict(kind=kind, pose=pose, usd_path=filename, surface_path=surface,
            size_m=(hi-lo).tolist(), landmarks=local_landmarks, regions=region_names,
            visual_bounds_m=[(visual_lo-center).tolist(), (visual_hi-center).tolist()],
            visual_size_m=(visual_hi-visual_lo).tolist(),
            visual_triangles=sum(len(mesh['triangles']) for mesh in meshes),
            coordinate_frame='source_geometry_bounds_center',
            collider_regions=[c['region'] for c in colliders], material_names=[m['name'] for m in materials],
            material_skin=[m['skin'] for m in materials], triangles=len(surface_faces),
            render_verified=False, collision_verified=False))

    # Extract both hands from the supplied rest mesh, preserving corner UVs.
    # Bone weights distinguish skin from sleeves in the merged FBX mesh.
    for side in ('left', 'right'):
        status('Extracting '+side+' hand and closing wrist boundary')
        wrist = bone_point(side+'_wrist')
        forward = (bone_point(side+'_middle3', True)-wrist).normalized()
        across = (bone_point(side+'_index1')-bone_point(side+'_pinky1')).normalized()
        palm = forward.cross(across).normalized() * (1 if side == 'left' else -1)
        x_axis = forward.cross(palm).normalized()
        rotation = Matrix((x_axis, forward, palm))
        transform = rotation.to_4x4() @ Matrix.Scale(metric_scale,4)
        selected = []
        for d in rest:
            projection = np.array([forward.dot(Vector(p)-wrist) * metric_scale for p in d['points']])
            keep = np.array([w[side]>=.5 for w in d['hand_membership']]) & (projection>=-.012)
            mask = np.all(keep[d['triangles']],axis=1) & np.isin(d['material'], list(skin_materials))
            if not mask.any(): continue
            new = {**d, 'triangles':d['triangles'][mask], 'normals':d['normals'][mask],
                   'uv':d['uv'][mask], 'material':d['material'][mask]}
            selected.append(new)
            # Close all open boundaries in the extracted skin surface. Cap
            # normals/UVs are newly authored; original surface data is unchanged.
            bm = bmesh.new()
            try:
                used = np.unique(new['triangles'])
                mapping = {int(i):bm.verts.new(d['points'][i]) for i in used}
                for face in new['triangles']: bm.faces.new([mapping[int(i)] for i in face])
                boundaries = [e for e in bm.edges if e.is_boundary]
                filled = bmesh.ops.holes_fill(bm, edges=boundaries, sides=0)['faces']
                bmesh.ops.triangulate(bm, faces=filled)
                bm.normal_update();bm.verts.index_update()
                original_sets = {frozenset(int(i) for i in face) for face in new['triangles']}
                reverse = {v:i for i,v in mapping.items()}
                caps = [face for face in bm.faces if frozenset(reverse[v] for v in face.verts) not in original_sets]
                if caps:
                    cap_tris = np.array([[reverse[v] for v in f.verts] for f in caps],dtype=np.int32)
                    cap = {**d, 'triangles':cap_tris,
                           'normals':np.array([[tuple(f.normal)]*3 for f in caps]),
                           'uv':np.full((len(caps),3,2),.5),
                           'material':np.full(len(caps), min(skin_materials),dtype=np.int32)}
                    selected.append(cap)
                if any(e.is_boundary for e in bm.edges):
                    raise ValueError('Hand wrist cap has unclosed boundaries')
            finally:
                bm.free()
        if not selected:
            raise ValueError('No skin hand triangles found: ' + side)
        emit(side+'_hand', selected, transform, {'wrist':tuple(wrist)}, 'flat_palm_up')

    status('Posing full body: arms down, slight forward elbow bend')
    segments = [(side+'_'+a, side+'_'+b) for side in ('left','right')
                for a,b in (('shoulder','elbow'),('elbow','wrist'))]
    lengths_before = {(a,b):(bone_point(b)-bone_point(a)).length * metric_scale
                      for a,b in segments}

    def aim(name, child_name, direction):
        bone = rig.pose.bones[names[name]]
        bpy.context.view_layer.update()
        # Imported FBX bone tails are display axes, not necessarily joint axes.
        # Rotate the actual shoulder->elbow or elbow->wrist segment instead.
        child = rig.pose.bones[names[child_name]]
        current = (child.head-bone.head).normalized()
        desired = rig.matrix_world.to_3x3().inverted() @ Vector(direction)
        rotation = current.rotation_difference(desired.normalized())
        matrix = bone.matrix.copy()
        origin = matrix.translation.copy()
        bone.matrix = (Matrix.Translation(origin) @ rotation.to_matrix().to_4x4()
                       @ Matrix.Translation(-origin) @ matrix)
        bpy.context.view_layer.update()
    for side in ('left', 'right'):
        sign = 1 if bone_point(side+'_shoulder').x >= bone_point('pelvis').x else -1
        aim(side+'_shoulder', side+'_elbow', (sign*.16, 0, -1))
        aim(side+'_elbow', side+'_wrist', (sign*.05, -.12, -1))
    arm_checks = []
    for a,b in segments:
        displacement = (bone_point(b)-bone_point(a)) * metric_scale
        length = displacement.length
        before = lengths_before[(a,b)]
        if not .12 <= before <= .45 or abs(length-before) > max(.001,before*.005):
            raise ValueError('Arm segment length changed or invalid: '+a+' -> '+b)
        if -displacement.z / length < .90:
            raise ValueError('Arm segment does not point downward: '+a+' -> '+b)
        arm_checks.append(dict(start=a,end=b,rest_length_m=before,posed_length_m=length,
                               downward_fraction=-displacement.z/length))
    body = collect()
    body_extra_visuals = []
    hair = dict(mode=hair_mode, original_hairstyle_restored=False)
    if hair_mode == 'short':
        from _synbody_hair import build_short_hair, make_headwear_occlusion_test
        # Hands retain the exact original material table and USD output.
        hair_material = len(materials)
        materials.append(dict(name='replacement_short_hair', color=[.018, .010, .006, 1.0],
                              roughness=.78, metallic=0.0, textures={},
                              alpha_cutout=False, skin=False))
        headwear_materials = {index for index, material in enumerate(materials)
                              if material['name'].split('.')[0] == 'current_hat'}
        occlusion_test = make_headwear_occlusion_test(body, headwear_materials, metric_scale)
        status('Adding replacement short hair on the evaluated scalp')
        hair_mesh, hair_details = build_short_hair(
            body, skin_materials, tuple(bone_point('head')), hair_material,
            seed=int(source.parent.name), metric_scale=metric_scale, occlusion_test=occlusion_test)
        if len(hair_mesh['triangles']):
            body_extra_visuals.append(hair_mesh)
        hair.update(hair_details, provenance='procedural replacement; original FBX unchanged',
                    visual_only=True, participates_in_colliders=False,
                    participates_in_contact_surface=False)
    metric = Matrix.Scale(metric_scale,4)
    emit('body',body,metric,{name:tuple(bone_point(name)) for name in
         ('pelvis','head','left_shoulder','right_shoulder','left_elbow','right_elbow',
          'left_wrist','right_wrist')},'standing_arms_down', extra_visuals=body_extra_visuals)
    body_record = next(v for v in variants if v['kind']=='body')
    body_record['landmarks']['feet'] = [0,0,-body_record['size_m'][2]/2]
    body_record['arm_pose_checks'] = arm_checks
    if not 1.2 <= body_record['size_m'][2] <= 2.3:
        raise ValueError('Posed body metric height is invalid')
    for variant in variants:
        if variant['kind'] != 'body' and not (.12<=variant['size_m'][1]<=.30 and .015<=variant['size_m'][2]<=.08):
            raise ValueError('Extracted hand dimensions invalid: ' + str(variant['size_m']))
    record = dict(version=VERSION, subject=source.parent.name, source_fbx=str(source),
        conversion_options=options, hair=hair,
        source_fingerprint={'size':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns},
        unit='m', up_axis='Z', body_facing='-Y', hand_fingertips='+Y', hand_palm='+Z',
        metric_scale=metric_scale, variants=variants, texture_files=sorted(copied_images.values()),
        materials=materials, pose_driver='FBX armature; static baked geometry',
        metadata_npz_present=(source.parent/'meta_smplx.npz').is_file(),
        runtime_verified=False, version_notes='No SMPL-X model or runtime animation required')
    (output / 'metadata.json').write_text(json.dumps(record,indent=2))
    status('Complete: metadata.json and three USD variants written')


if __name__ == '__main__':
    main()
