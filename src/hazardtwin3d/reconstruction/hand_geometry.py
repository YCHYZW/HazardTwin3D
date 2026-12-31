"""Trusted collidable hand surrogate and one-piece graspable knife USD."""
from pathlib import Path
import math


def ellipsoid_mesh(radii,columns=24,rows=16):
    """Bake ellipsoids into meshes; scaled PhysX spheres would inflate fingers."""
    points=[(0.,0.,radii[2])]
    for row in range(1,rows):
        phi=math.pi*row/rows
        for column in range(columns):
            theta=2*math.pi*column/columns
            points.append((radii[0]*math.sin(phi)*math.cos(theta),
                           radii[1]*math.sin(phi)*math.sin(theta),radii[2]*math.cos(phi)))
    points.append((0.,0.,-radii[2]));south=len(points)-1
    faces=[]
    for column in range(columns):
        a=1+column;b=1+(column+1)%columns
        faces.append((0,a,b))
    for row in range(rows-2):
        for column in range(columns):
            a=1+row*columns+column;b=1+row*columns+(column+1)%columns
            c=a+columns;d=b+columns
            faces.extend([(a,c,b),(b,c,d)])
    for column in range(columns):
        a=1+(rows-2)*columns+column;b=1+(rows-2)*columns+(column+1)%columns
        faces.append((a,south,b))
    normals=[]
    for point in points:
        n=[point[i]/radii[i]**2 for i in range(3)];length=math.sqrt(sum(v*v for v in n))
        normals.append(tuple(v/length for v in n))
    return points,faces,normals


def blade_edges(size):
    length,width,_=size
    return [[[-.12*length,-.5*width,0],[.40*length,-.3*width,0]],
            [[.40*length,-.3*width,0],[.5*length,0,0]]]


def write_hand_asset(path, kind, size, rgba, handle_rgba=None):
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,UsdShade
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(path));UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(stage,'/Asset');stage.SetDefaultPrim(root.GetPrim())
    link=UsdGeom.Xform.Define(stage,'/Asset/base_link').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(link);UsdPhysics.MassAPI.Apply(link).CreateMassAttr(.2)
    def material(name,color,metallic=0):
        mat=UsdShade.Material.Define(stage,'/Asset/Looks/'+name)
        shader=UsdShade.Shader.Define(stage,mat.GetPath().pathString+'/Shader')
        # Registered USDObject materials must be recognizable by OmniGibson's
        # MaterialPrim loader, just like the existing faucet and ring assets.
        # UsdPreviewSurface falls back to MaterialPrim without mdl/mtl names.
        shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'),'mdl')
        shader.SetSourceAssetSubIdentifier('OmniPBR','mdl')
        shader.CreateInput('diffuse_color_constant',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color[:3]))
        shader.CreateInput('roughness_constant',Sdf.ValueTypeNames.Float).Set(.3 if metallic else .65)
        shader.CreateInput('metallic_constant',Sdf.ValueTypeNames.Float).Set(float(metallic))
        shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
        return mat
    def finish(geom,position,scale,mat):
        geom.AddTranslateOp().Set(Gf.Vec3d(*position));geom.AddScaleOp().Set(Gf.Vec3f(*scale))
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
        # OmniGibson treats CollisionAPI geometry as guide-purpose colliders,
        # excluded from rendering. Keep a separate material-bound visual copy
        # under the same rigid link so both representations follow its pose.
        visual_path=Sdf.Path(str(geom.GetPath())+'_visual')
        if not Sdf.CopySpec(stage.GetRootLayer(),geom.GetPath(),stage.GetRootLayer(),visual_path):
            raise RuntimeError(f'Could not create visual geometry for {geom.GetPath()}')
        UsdGeom.Imageable(stage.GetPrimAtPath(visual_path)).CreatePurposeAttr(UsdGeom.Tokens.default_)
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        geom.CreatePurposeAttr(UsdGeom.Tokens.guide)
    w,l,h=size
    if kind in {'palm_fingers_v1','human_body_v1'}:
        mat=material('skin',rgba)
        def ellipsoid(name,position,scale,body_mat=None):
            points,faces,normals=ellipsoid_mesh(scale)
            shape=UsdGeom.Mesh.Define(stage,'/Asset/base_link/'+name)
            shape.CreatePointsAttr([Gf.Vec3f(*p) for p in points]);shape.CreateFaceVertexCountsAttr([3]*len(faces))
            shape.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
            shape.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals]);shape.SetNormalsInterpolation('vertex')
            shape.CreateSubdivisionSchemeAttr('none')
            finish(shape,position,(1,1,1),body_mat or mat)
            UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
        if kind=='human_body_v1':
            shirt=material('shirt',rgba);skin=material('body_skin',[.65,.42,.30,1])
            jeans=material('jeans',[.08,.13,.20,1]);shoes=material('shoes',[.025,.027,.03,1])
            ellipsoid('head',(0,0,.42*h),(.14*w,.33*l,.08*h),skin)
            ellipsoid('hair',(0,.02*l,.46*h),(.145*w,.30*l,.04*h),shoes)
            for sign in (-1,1):
                ellipsoid('ear_'+str(sign).replace('-','minus'),(sign*.14*w,0,.42*h),(.028*w,.09*l,.025*h),skin)
            ellipsoid('neck',(0,0,.34*h),(.085*w,.22*l,.055*h),skin)
            ellipsoid('torso',(0,0,.20*h),(.32*w,.46*l,.18*h),shirt)
            ellipsoid('pelvis',(0,0,-.03*h),(.30*w,.43*l,.075*h),jeans)
            ellipsoid('nose',(0,-.32*l,.415*h),(.035*w,.08*l,.015*h),skin)
            for sign,name in ((-1,'left'),(1,'right')):
                ellipsoid(name+'_upper_arm',(sign*.39*w,0,.21*h),(.105*w,.28*l,.13*h),shirt)
                ellipsoid(name+'_forearm',(sign*.43*w,0,-.025*h),(.07*w,.22*l,.14*h),skin)
                ellipsoid(name+'_hand',(sign*.43*w,0,-.19*h),(.07*w,.19*l,.055*h),skin)
                ellipsoid(name+'_leg',(sign*.15*w,0,-.27*h),(.12*w,.33*l,.21*h),jeans)
                ellipsoid(name+'_shoe',(sign*.15*w,0,-.475*h),(.135*w,.50*l,.025*h),shoes)
            stage.GetRootLayer().Save();return str(path.resolve())
        ellipsoid('palm',(-.06*w,-.08*l,0),(.34*w,.24*l,.5*h))
        ellipsoid('wrist',(-.05*w,-.34*l,0),(.24*w,.16*l,.38*h))
        for i,(x,finger_length) in enumerate([(-.31,.32),(-.12,.40),(.07,.37),(.25,.30)]):
            # Continuous slender ellipsoids, with real collision per finger.
            ellipsoid('finger_'+str(i),(x*w,(.10+finger_length/2)*l,0),(.07*w,finger_length*l/2,.28*h))
        ellipsoid('thumb',(.32*w,-.07*l,0),(.18*w,.09*l,.32*h))
    elif kind=='knife_edge_v1':
        metal=material('blade',[.62,.65,.68,1],.85);handle=material('handle',handle_rgba or [.025,.027,.03,1])
        grip=UsdGeom.Cube.Define(stage,'/Asset/base_link/handle');grip.CreateSizeAttr(1.)
        finish(grip,(-.31*w,0,0),(.38*w,.64*l,h),handle)
        # Extruded tapered blade; edges are exactly those returned by blade_edges.
        outline=[[-.12*w,-.5*l],[.40*w,-.3*l],[.5*w,0],[.36*w,.38*l],[-.12*w,.38*l]]
        thickness=min(h*.22,.003)
        vertices=[(x,y,z) for z in (-thickness/2,thickness/2) for x,y in outline]
        faces=[(0,2,1),(0,3,2),(0,4,3),(5,6,7),(5,7,8),(5,8,9)]
        for i in range(5):
            j=(i+1)%5;faces.extend([(i,j,j+5),(i,j+5,i+5)])
        mesh=UsdGeom.Mesh.Define(stage,'/Asset/base_link/blade')
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices]);mesh.CreateFaceVertexCountsAttr([3]*len(faces))
        mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f]);mesh.CreateSubdivisionSchemeAttr('none')
        finish(mesh,(0,0,0),(1,1,1),metal)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        for i in range(3):
            rivet=UsdGeom.Sphere.Define(stage,f'/Asset/base_link/rivet_{i}');rivet.CreateRadiusAttr(1.)
            rivet.AddTranslateOp().Set(Gf.Vec3d((-.43+i*.11)*w,0,h/2+.0004))
            rivet.AddScaleOp().Set(Gf.Vec3f(.002,.002,.0005))
            UsdShade.MaterialBindingAPI.Apply(rivet.GetPrim()).Bind(metal)
    else: raise ValueError('Unsupported hand task geometry')
    stage.GetRootLayer().Save();return str(path.resolve())


def prepare_hand_assets(resolved,output_dir):
    logical={o['id']:o for o in resolved['objects']}
    for config in resolved['omnigibson_config']['objects']:
        obj=logical.get(config['name'])
        if obj is None or not obj.get('hand_geometry'): continue
        from .knife_assets import prepare_knife_asset
        if obj.get('hand_geometry') == 'knife_edge_v1' and prepare_knife_asset(config, obj):
            continue
        from .synbody import prepare_static_human
        if prepare_static_human(config, obj):
            continue
        path=write_hand_asset(Path(output_dir)/'hand_assets'/f"{obj['id']}.usda",
                              obj['hand_geometry'],obj['size_m'],obj['rgba'],
                              handle_rgba=obj.get('knife_handle_rgba'))
        config.clear();config.update(type='USDObject',name=obj['id'],usd_path=path,
            category=obj['semantic_category'],position=obj['position_m'],orientation=obj['orientation_xyzw'],
            fixed_base=obj['fixed_base'],visual_only=False,include_default_states=True)
