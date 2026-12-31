"""Trusted torus fallback; native catalog assets are preferred by the shared search."""
import math
from pathlib import Path


def torus_mesh(size, major_steps=48, minor_steps=16):
    points, faces = [], []
    for i in range(major_steps):
        u = math.tau*i/major_steps
        for j in range(minor_steps):
            v = math.tau*j/minor_steps
            radius = .34+.16*math.cos(v)
            points.append((radius*math.cos(u)*size[0],radius*math.sin(u)*size[1],.5*math.sin(v)*size[2]))
    for i in range(major_steps):
        for j in range(minor_steps):
            a=i*minor_steps+j; b=((i+1)%major_steps)*minor_steps+j
            c=((i+1)%major_steps)*minor_steps+(j+1)%minor_steps; d=i*minor_steps+(j+1)%minor_steps
            faces.extend((a,b,c,a,c,d))
    return points,faces


def prepare_falling_assets(resolved,output_dir):
    rings = [o for o in resolved['objects'] if o.get('falling_ring')]
    if not rings: return
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf
    folder = Path(output_dir)/'falling_assets'; folder.mkdir(parents=True,exist_ok=True)
    configs = {o['name']:o for o in resolved['omnigibson_config']['objects']}
    for obj in rings:
        path = folder/f"{obj['id']}.usda"
        stage=Usd.Stage.CreateNew(str(path)) if not path.exists() else Usd.Stage.Open(str(path))
        root=UsdGeom.Xform.Define(stage,'/Ring'); stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage,1.)
        link=UsdGeom.Xform.Define(stage,'/Ring/base_link')
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(.15)
        mesh=UsdGeom.Mesh.Define(stage,'/Ring/base_link/visuals/torus')
        points,faces=torus_mesh(obj['size_m'])
        mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr([3]*(len(faces)//3));mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateSubdivisionSchemeAttr('none')
        mat=UsdShade.Material.Define(stage,'/Ring/Looks/material')
        shader=UsdShade.Shader.Define(stage,'/Ring/Looks/material/Shader')
        shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'),'mdl');shader.SetSourceAssetSubIdentifier('OmniPBR','mdl')
        shader.CreateImplementationSourceAttr('sourceAsset')
        shader.CreateInput('diffuse_color_constant',Sdf.ValueTypeNames.Color3f).Set(tuple(obj['rgba'][:3]))
        shader.CreateInput('roughness_constant',Sdf.ValueTypeNames.Float).Set(obj['roughness'])
        shader.CreateInput('metallic_constant',Sdf.ValueTypeNames.Float).Set(obj['metallic'])
        mat.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        # Multiple small convex collision spheres preserve the central hole.
        for i in range(16):
            u=math.tau*i/16
            sphere=UsdGeom.Sphere.Define(stage,f'/Ring/base_link/collisions/part_{i}')
            sphere.CreateRadiusAttr(1.)
            xform=UsdGeom.Xformable(sphere.GetPrim())
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set((.34*math.cos(u)*obj['size_m'][0],.34*math.sin(u)*obj['size_m'][1],0.))
            xform.AddScaleOp().Set((.16*obj['size_m'][0],.16*obj['size_m'][1],.5*obj['size_m'][2]))
            UsdPhysics.CollisionAPI.Apply(sphere.GetPrim());sphere.MakeInvisible()
        stage.GetRootLayer().Save()
        config=configs[obj['id']]
        for key in ('primitive_type','scale','rgba','bounding_box','category','model'): config.pop(key,None)
        config.update(type='USDObject',usd_path=str(path.resolve()),fixed_base=obj.get('fixed_base', False),visual_only=False)
