"""Trusted smooth faucet geometry; models continue to select a catalog asset."""
import math
from pathlib import Path


def gooseneck_mesh(size, bend_steps=48, radial_steps=32):
    """Sweep a circular tube around a tangent-continuous upright/arch/spout path."""
    width, depth, height = size
    tube = min(width*.18, depth*.055, height*.032)
    bend = (depth-2*tube)/2
    rear = bend
    bottom = -height/2
    arch_z = height/2-bend-tube
    points = []
    for i in range(9):
        points.append((rear, bottom+.018+(arch_z-bottom-.018)*i/8, 0., 1.))
    for i in range(1,bend_steps+1):
        angle = math.pi*i/bend_steps
        points.append((bend*math.cos(angle), arch_z+bend*math.sin(angle),
                       -math.sin(angle), math.cos(angle)))
    for i in range(1,6):
        points.append((-rear, arch_z-height*.14*i/5, 0., -1.))
    vertices, normals, faces = [], [], []
    for y,z,dy,dz in points:
        for i in range(radial_steps):
            angle=2*math.pi*i/radial_steps
            normal=(math.cos(angle), math.sin(angle)*dz, -math.sin(angle)*dy)
            vertices.append((tube*normal[0], y+tube*normal[1], z+tube*normal[2]))
            normals.append(normal)
    for ring in range(len(points)-1):
        for i in range(radial_steps):
            a=ring*radial_steps+i
            b=ring*radial_steps+(i+1)%radial_steps
            c=a+radial_steps;d=b+radial_steps
            faces.extend([(a,c,b),(b,c,d)])
    # Cap only the base. Leave a real dark opening at the downward spout.
    vertices.append((0,rear,points[0][1]));normals.append((0,0,-1))
    center=len(vertices)-1
    for i in range(radial_steps):
        faces.append((center,i,(i+1)%radial_steps))
    return dict(vertices=vertices,normals=normals,faces=faces,
                tube_radius=tube,base_y=rear,base_z=bottom)


def write_faucet_asset(path,size,rgba,roughness,metallic,include_handle=True):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    root=UsdGeom.Xform.Define(stage,'/Faucet');stage.SetDefaultPrim(root.GetPrim())
    link=UsdGeom.Xform.Define(stage,'/Faucet/base_link').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(link)
    UsdPhysics.MassAPI.Apply(link).CreateMassAttr(.8)
    material=UsdShade.Material.Define(stage,'/Faucet/Chrome')
    shader=UsdShade.Shader.Define(stage,'/Faucet/Chrome/Shader')
    shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    shader.CreateInput('diffuse_color_constant',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
    shader.CreateInput('roughness_constant',Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('metallic_constant',Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    data=gooseneck_mesh(size)
    mesh=UsdGeom.Mesh.Define(stage,'/Faucet/base_link/tube_visual')
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in data['vertices']])
    mesh.CreateFaceVertexCountsAttr([3]*len(data['faces']))
    mesh.CreateFaceVertexIndicesAttr([i for face in data['faces'] for i in face])
    mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in data['normals']])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    def cylinder(name,radius,length,position,collision=False):
        geom=UsdGeom.Cylinder.Define(stage,'/Faucet/base_link/'+name)
        geom.CreateRadiusAttr(radius);geom.CreateHeightAttr(length)
        geom.CreateAxisAttr('Z');geom.AddTranslateOp().Set(Gf.Vec3d(*position))
        # OmniGibson's rigid mesh loader requires scale on every translated prim.
        geom.AddScaleOp().Set(Gf.Vec3f(1.,1.,1.))
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(material)
        if collision:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            # Collision copy stays hidden; visuals are separate sibling prims.
            geom.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    width,depth,height=size
    cylinder('base_visual',width*.42,.018,(0,data['base_y'],data['base_z']+.009))
    cylinder('stem_collision',data['tube_radius'],height*.60,
             (0,data['base_y'],data['base_z']+.018+height*.30),True)
    cylinder('base_collision',width*.42,.018,(0,data['base_y'],data['base_z']+.009),True)
    # Side control with a thin horizontal lever.
    if include_handle:
        cylinder('control_visual',width*.20,.055,(width*.30,data['base_y'],data['base_z']+.045))
        lever=UsdGeom.Cube.Define(stage,'/Faucet/base_link/lever_visual')
        lever.CreateSizeAttr(1.)
        lever.AddTranslateOp().Set(Gf.Vec3d(width*.30,data['base_y'],data['base_z']+.078))
        lever.AddScaleOp().Set(Gf.Vec3d(width*.35,.012,.008))
        UsdShade.MaterialBindingAPI.Apply(lever.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    return str(path.resolve())


def prepare_faucets(resolved,output_dir):
    """Like stove control USD preparation, replace catalog placeholders before load."""
    logical={obj['id']:obj for obj in resolved['objects']}
    for config in resolved['omnigibson_config']['objects']:
        obj=logical.get(config['name'])
        if obj is None or not obj.get('smooth_faucet'):
            continue
        path=write_faucet_asset(Path(output_dir)/'faucet_assets'/f"{obj['id']}.usda",
                               obj['size_m'],obj['rgba'],obj['roughness'],obj['metallic'],
                               include_handle=not obj.get('physical_faucet_handle',False))
        config.clear()
        config.update(type='USDObject',name=obj['id'],usd_path=path,category='faucet',
                      position=obj['position_m'],orientation=obj['orientation_xyzw'],
                      fixed_base=True,visual_only=False,include_default_states=True)
