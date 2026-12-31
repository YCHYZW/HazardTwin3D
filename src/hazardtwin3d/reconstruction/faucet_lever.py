"""Connected side-lever faucet geometry, with one passive physical hinge.

The mount is at the actual stem centre, not at the faucet bounding-box edge.
The robot grasps the lever tip and follows its circular path about the hinge.
"""
import math
from pathlib import Path
from .faucet_geometry import gooseneck_mesh

STYLE = 'side_lever_v1'


def lever_dimensions(size):
    tube = gooseneck_mesh(size)['tube_radius']
    scale = max(.8, min(1.25, size[2] / .4))
    return dict(pivot_height_m=.065 * scale, housing_radius_m=.021 * scale,
                housing_length_m=.035 * scale, hub_x_m=.046 * scale,
                hub_radius_m=.017 * scale, hub_length_m=.016 * scale,
                lever_radius_m=.0065 * scale, lever_length_m=.075 * scale,
                grasp_local_m=[.046 * scale, 0., .060 * scale],
                approach_clearance_m=.05, fingertip_offset_m=.1034,
                stem_radius_m=tube)


def lever_control_geometry(faucet):
    from .water_safety import _world
    d = lever_dimensions(faucet['size_m'])
    d['pivot_height_m'] = faucet.get('handle_pivot_height_m', d['pivot_height_m'])
    mesh = gooseneck_mesh(faucet['size_m'])
    pivot = [0., mesh['base_y'], mesh['base_z'] + d['pivot_height_m']]
    angle = math.radians(faucet.get('handle_mount_yaw_deg', 0.))
    def mounted(v):
        return [pivot[0] + v[0]*math.cos(angle) - v[1]*math.sin(angle),
                pivot[1] + v[0]*math.sin(angle) + v[1]*math.cos(angle), pivot[2] + v[2]]
    grasp = mounted(d['grasp_local_m'])
    approach_local = d['grasp_local_m'][:]
    approach_local[0] += d['fingertip_offset_m'] + d['approach_clearance_m']
    approach = mounted(approach_local)
    x, y, z, w = faucet['orientation_xyzw']
    s, c = math.sin(angle/2), math.cos(angle/2)
    orientation = [x*c+y*s, y*c-x*s, z*c+w*s, w*c-z*s]
    return dict(position_m=_world(pivot, faucet), approach_target_m=_world(approach, faucet),
                orientation_xyzw=orientation, handle_style=STYLE,
                grasp_roll_deg=faucet.get('handle_grasp_roll_deg', 0.),
                geometry=d, faucet_size_m=list(faucet['size_m']),
                grasp_position_m=_world(grasp, faucet))


def lever_grasp_local(size, angle_rad=0.):
    x, y, z = lever_dimensions(size)['grasp_local_m']
    return [x, y * math.cos(angle_rad) - z * math.sin(angle_rad),
            y * math.sin(angle_rad) + z * math.cos(angle_rad)]


def write_lever_asset(path, size):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path)); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Lever'); stage.SetDefaultPrim(root.GetPrim())
    d = lever_dimensions(size)
    mat = UsdShade.Material.Define(stage, '/Lever/Chrome')
    shader = UsdShade.Shader.Define(stage, '/Lever/Chrome/Shader')
    shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    for key, value in [('roughness_constant', .20), ('metallic_constant', .85)]:
        shader.CreateInput(key, Sdf.ValueTypeNames.Float).Set(value)
    shader.CreateInput('diffuse_color_constant', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.63,.66,.68))
    shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
    for name, mass in [('base_link', .10), ('rotor', .025)]:
        link = UsdGeom.Xform.Define(stage, '/Lever/' + name)
        link.AddTranslateOp().Set(Gf.Vec3d(0,0,0)); link.AddOrientOp().Set(Gf.Quatf(1))
        link.AddScaleOp().Set(Gf.Vec3f(1,1,1))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(mass)
    def cylinder(link, name, radius, length, position, axis='X'):
        p = '/Lever/' + link + '/' + name
        geom = UsdGeom.Cylinder.Define(stage, p)
        geom.CreateRadiusAttr(radius); geom.CreateHeightAttr(length); geom.CreateAxisAttr(axis)
        geom.AddTranslateOp().Set(Gf.Vec3d(*position)); geom.AddScaleOp().Set(Gf.Vec3f(1,1,1))
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        Sdf.CopySpec(stage.GetRootLayer(), p, stage.GetRootLayer(), p + '_visual')
        stage.GetPrimAtPath(p + '_visual').RemoveAPI(UsdPhysics.CollisionAPI)
        geom.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    length = d['housing_length_m']
    cylinder('base_link','valve_body',d['housing_radius_m'],length,(length/2,0,0))
    cylinder('rotor','hub',d['hub_radius_m'],d['hub_length_m'],(d['hub_x_m'],0,0))
    length = d['lever_length_m']
    cylinder('rotor','lever',d['lever_radius_m'],length,(d['hub_x_m'],0,length/2+.010),'Z')
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/Lever/base_link/knob_hinge')
    joint.CreateBody0Rel().SetTargets(['/Lever/base_link']); joint.CreateBody1Rel().SetTargets(['/Lever/rotor'])
    joint.CreateAxisAttr('X'); joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,0)); joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1)); joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateLowerLimitAttr(0); joint.CreateUpperLimitAttr(90)
    PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateJointFrictionAttr(.025)
    state = PhysxSchema.JointStateAPI.Apply(joint.GetPrim(), 'angular')
    state.CreatePositionAttr(0); state.CreateVelocityAttr(0)
    stage.GetRootLayer().Save()
    return str(path.resolve())
