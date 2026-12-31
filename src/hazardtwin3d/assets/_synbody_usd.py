"""Small static-mesh USD writer shared by the SynBody Blender worker and tests.

No pxr dependency: Blender supplies evaluated triangles, face-varying normals,
UVs and bone-region labels. Visuals and physics proxies are separate geometry.
"""
import json
import math
from pathlib import Path
import re

VERSION = 'synbody_static_v2'


def identifier(value):
    value = re.sub(r'[^A-Za-z0-9_]', '_', value)
    return value if value and not value[0].isdigit() else 'item_' + value


def atom(value):
    if isinstance(value, (list, tuple)):
        return '(' + ', '.join(atom(v) for v in value) + ')'
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Non-finite mesh coordinate')
    return format(value, '.8g')


def array(file, declaration, values, interpolation=None):
    file.write(declaration + ' = [\n')
    for start in range(0, len(values), 128):
        file.write(', '.join(atom(v) for v in values[start:start+128]))
        if start + 128 < len(values):
            file.write(',')
        file.write('\n')
    file.write(']' + (' (interpolation = "'+interpolation+'")' if interpolation else '') + '\n')


def scale_op(file):
    # OmniGibson recursively reads this attribute even for identity transforms.
    file.write('float3 xformOp:scale = (1, 1, 1)\n'
               'uniform token[] xformOpOrder = ["xformOp:scale"]\n')


def write_usd(path, meshes, materials, colliders):
    path = Path(path)
    if not meshes or not colliders:
        raise ValueError('Both visual meshes and regional colliders are required')
    with path.open('w') as file:
        file.write('#usda 1.0\n(defaultPrim = "Asset"\nmetersPerUnit = 1\nupAxis = "Z")\n')
        file.write('def Xform "Asset" {\n')
        scale_op(file)
        file.write('def Scope "Looks" {\n')
        for index, mat in enumerate(materials):
            name = 'material_' + str(index)
            file.write(f'def Material "{name}" {{\n'
                       f'token outputs:mdl:surface.connect = </Asset/Looks/{name}/Shader.outputs:out>\n'
                       'def Shader "Shader" {\n'
                       'uniform token info:implementationSource = "sourceAsset"\n'
                       'uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@\n'
                       'uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"\n')
            file.write('color3f inputs:diffuse_color_constant = ' + atom(mat['color'][:3]) + '\n')
            file.write('float inputs:reflection_roughness_constant = ' + atom(mat['roughness']) + '\n')
            file.write('float inputs:metallic_constant = ' + atom(mat.get('metallic', 0)) + '\n')
            for key, target in [('base_color', 'diffuse_texture'), ('normal', 'normalmap_texture'),
                                ('roughness', 'reflectionroughness_texture')]:
                texture = mat.get('textures', {}).get(key)
                if texture:
                    if any(c in texture for c in '@\n\r'):
                        raise ValueError('Invalid texture path')
                    color_space = 'sRGB' if key=='base_color' else 'raw'
                    file.write(f'asset inputs:{target} = @{texture}@ (colorSpace = "{color_space}")\n')
            if mat.get('textures', {}).get('normal'):
                # Blender normal maps use OpenGL tangent convention.
                file.write('bool inputs:flip_tangent_v = false\n')
            if mat.get('textures', {}).get('roughness'):
                file.write('float inputs:reflection_roughness_texture_influence = 1\n')
            if mat.get('alpha_cutout'):
                opacity = mat.get('textures', {}).get('opacity')
                if not opacity:
                    raise ValueError('Alpha material has no extracted opacity image')
                file.write(f'asset inputs:opacity_texture = @{opacity}@ (colorSpace = "raw")\n')
                # mono_alpha is MDL's enum index 0; average is 1.
                file.write('int inputs:opacity_mode = '+('0' if mat.get('opacity_channel')=='alpha' else '1')+'\n')
                file.write('bool inputs:enable_opacity = true\n'
                           'bool inputs:enable_opacity_texture = true\n'
                           'float inputs:opacity_threshold = 0.5\n')
            file.write('token outputs:out\n}\n}\n')
        file.write('}\ndef Xform "base_link" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {\n'
                   'bool physics:rigidBodyEnabled = true\nfloat physics:mass = 1\n')
        scale_op(file)
        for index, mesh in enumerate(meshes):
            file.write(f'def Mesh "visual_{index}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{\n')
            scale_op(file)
            file.write('uniform token purpose = "default"\n'
                       'uniform token subdivisionScheme = "none"\nbool doubleSided = true\n')
            array(file, 'point3f[] points', mesh['points'])
            array(file, 'int[] faceVertexCounts', [3] * len(mesh['triangles']))
            array(file, 'int[] faceVertexIndices', [i for tri in mesh['triangles'] for i in tri])
            array(file, 'normal3f[] normals', mesh['normals'], interpolation='faceVarying')
            array(file, 'texCoord2f[] primvars:st', mesh['uv'], interpolation='faceVarying')
            file.write(f'rel material:binding = </Asset/Looks/material_{mesh["material"]}>\n')
            file.write('}\n')
        for index, collider in enumerate(colliders):
            file.write(f'def Mesh "collision_{index}_{identifier(collider["region"])}" '
                       '(prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]) {\n')
            scale_op(file)
            file.write('uniform token purpose = "guide"\n'
                       'bool physics:collisionEnabled = true\n'
                       'token physics:approximation = "convexHull"\n'
                       'uniform token subdivisionScheme = "none"\n'
                       'custom string human:region = ' + json.dumps(collider['region']) + '\n')
            array(file, 'point3f[] points', collider['points'])
            array(file, 'int[] faceVertexCounts', [3] * len(collider['triangles']))
            array(file, 'int[] faceVertexIndices', [i for tri in collider['triangles'] for i in tri])
            file.write('}\n')
        file.write('}\n}\n')
