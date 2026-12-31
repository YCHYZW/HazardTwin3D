"""Passive gripper-turnable stove controls and native stove-state binding."""
import math
from pathlib import Path

# Native ykretu metadata and USD meta__base_link_togglebutton_leftBack_0_link.
# Scene positions are bbox centers (align_dataset_centers), while this marker
# is in the native base frame. Subtract base_link_offset, never add it.
YKRETU_NATIVE_BBOX = [0.7089878234863282, 0.8999997253417968, 1.0256470336914063]
YKRETU_BASE_LINK_OFFSET = [0.062347694096055783, -0.0014051897654367449, -0.06967743344767974]
YKRETU_NATIVE_KNOB_POSITION = [0.4051583908358728, -0.2564283099936718, 0.15535079531208584]
YKRETU_CONTROL_BBOX_RATIO = [(p - origin) / size for p, origin, size in
                            zip(YKRETU_NATIVE_KNOB_POSITION, YKRETU_BASE_LINK_OFFSET, YKRETU_NATIVE_BBOX)]


def stove_control_mount_guidance():
    x, y, z = YKRETU_CONTROL_BBOX_RATIO
    return (f'[{x:.6f}*size_x+0.012, {y:.6f}*size_y, {z:.6f}*size_z] '
            'relative to the stove bounding-box center, mapped from the native leftBack control marker')


def compile_stove_controls(objects, catalog):
    controls = []
    for obj in objects.values():
        if catalog[obj['asset_ref']]['category'] != 'stove':
            continue
        if obj['object_type'] != 'DatasetObject':
            continue  # Legacy V1 primitives have no native gas/heating state.
        # Native ykretu's controls face local +X (dataset togglebutton metadata).
        if obj.get('dataset_model') != 'ykretu':
            raise ValueError('Stove controls require a verified front-face mapping for this stove model')
        yaw = 2 * math.atan2(obj['orientation_xyzw'][2], obj['orientation_xyzw'][3])
        offset = [size * ratio for size, ratio in zip(obj['size_m'], YKRETU_CONTROL_BBOX_RATIO)]
        offset[0] += 0.012
        position = [obj['position_m'][0] + offset[0] * math.cos(yaw) - offset[1] * math.sin(yaw),
                    obj['position_m'][1] + offset[0] * math.sin(yaw) + offset[1] * math.cos(yaw),
                    obj['position_m'][2] + offset[2]]
        controls.append({'stove_id': obj['id'], 'object_name': f"{obj['id']}__gas_knob",
                         'position_m': position, 'orientation_xyzw': obj['orientation_xyzw'],
                         'approach_target_m': [position[0] + 0.10 * math.cos(yaw),
                                               position[1] + 0.10 * math.sin(yaw), position[2]],
                         'joint_name': 'knob_hinge', 'joint_limits_deg': [0, 90],
                         'on_angle_deg': 30, 'off_angle_deg': 10, 'initial_angle_deg': 0,
                         'grip_width_m': 0.018, 'grip_length_m': 0.060})
        controls[-1].update(mount_mapping='ykretu_native_leftBack_bbox_v2', local_mount_offset_m=offset)
    return controls


def verify_stove_control_mounts(resolved, catalog, tolerance_m=0.003):
    """Reject stale compiled controls; this is a pose check, not a GPU contact test."""
    expected = compile_stove_controls({o['id']: o for o in resolved['objects']}, catalog)
    actual = {c['stove_id']: c for c in resolved.get('stove_controls', [])}
    checks = []
    for control in expected:
        previous = actual.get(control['stove_id'])
        error = math.dist(previous['position_m'], control['position_m']) if previous else None
        checks.append(dict(stove_id=control['stove_id'], passed=error is not None and error <= tolerance_m,
                           position_error_m=error, expected_position_m=control['position_m'],
                           actual_position_m=previous.get('position_m') if previous else None,
                           mount_mapping=control['mount_mapping']))
    return dict(passed=all(c['passed'] for c in checks), checks=checks,
                tolerance_m=tolerance_m, runtime_geometry_verified=False)


def verify_knob_approach_clearance(resolved):
    """Conservative 8 cm gripper corridor against solid, fixed primitive boxes.

    Native mesh clearance and robot-link collisions still need runtime/visual
    review; this check specifically prevents a pedestal or cabinet blocking it.
    """
    checks = []
    for control in resolved.get('stove_controls', []):
        x, y, z, w = control['orientation_xyzw']
        axis = [1 - 2 * (y*y + z*z), 2 * (x*y + z*w), 2 * (x*z - y*w)]
        endpoints = [[control['position_m'][i] + distance * axis[i] for i in range(3)]
                     for distance in (0.06, 0.22)]
        checked = []
        for obj in resolved['objects']:
            if (obj['id'] == control['stove_id'] or obj.get('object_type') != 'PrimitiveObject'
                    or obj.get('primitive_type') != 'Cube' or not obj.get('fixed_base', True)
                    or obj.get('visual_only')):
                continue
            yaw = 2 * math.atan2(obj['orientation_xyzw'][2], obj['orientation_xyzw'][3])
            local = []
            for point in endpoints:
                dx, dy, dz = [point[i] - obj['position_m'][i] for i in range(3)]
                local.append([dx*math.cos(yaw) + dy*math.sin(yaw),
                              -dx*math.sin(yaw) + dy*math.cos(yaw), dz])
            low_t, high_t = 0.0, 1.0
            for i in range(3):
                extent = obj['size_m'][i]/2 + 0.04
                delta = local[1][i] - local[0][i]
                if abs(delta) < 1e-9:
                    if abs(local[0][i]) > extent:
                        low_t, high_t = 1.0, 0.0
                        break
                else:
                    enter, leave = sorted(((-extent-local[0][i])/delta, (extent-local[0][i])/delta))
                    low_t, high_t = max(low_t, enter), min(high_t, leave)
            if low_t <= high_t:
                raise ValueError(f"Knob {control['object_name']} gripper approach corridor is blocked by "
                                 f"{obj['id']}; move the pedestal/cabinet beside the stove, leaving an "
                                 "8 cm wide corridor 6–22 cm in front of the knob")
            checked.append(obj['id'])
        checks.append({'knob_id': control['object_name'], 'checked_solid_boxes': checked,
                       'corridor_endpoints_m': endpoints, 'corridor_radius_m': 0.04})
    return {'method': 'conservative_primitive_box_corridor', 'checks': checks,
            'full_mesh_or_robot_collision_check': False}


def valve_state(angle_rad, was_on, on_deg=30, off_deg=10, strict_on=False):
    if was_on:
        return angle_rad > math.radians(off_deg)
    return angle_rad > math.radians(on_deg) if strict_on else angle_rad >= math.radians(on_deg)


def write_knob_asset(path):
    """Author two collision-enabled rigid links and an undriven 0..90 deg hinge."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/Knob')
    stage.SetDefaultPrim(root.GetPrim())
    for name, mass in (('base_link', 0.1), ('rotor', 0.06)):
        link = UsdGeom.Xform.Define(stage, f'/Knob/{name}').GetPrim()
        # Author the rest frames explicitly, including schema-default values.
        # Loaders normalize Xforms before creating the articulation.
        xform = UsdGeom.Xformable(link)
        xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
        xform.AddOrientOp().Set(Gf.Quatf(1))
        xform.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
        UsdPhysics.RigidBodyAPI.Apply(link)
        UsdPhysics.MassAPI.Apply(link).CreateMassAttr(mass)
    def visual_copy(geom):
        path = geom.GetPath()
        visual_path = str(path) + '_visual'
        Sdf.CopySpec(stage.GetRootLayer(), path, stage.GetRootLayer(), visual_path)
        stage.GetPrimAtPath(visual_path).RemoveAPI(UsdPhysics.CollisionAPI)
    def cylinder(path, radius, length, x, color):
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateAxisAttr('X')
        geom.CreateRadiusAttr(radius)
        geom.CreateHeightAttr(length)
        geom.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
        geom.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        visual_copy(geom)
    cylinder('/Knob/base_link/mount', 0.036, 0.008, 0, (0.3, 0.3, 0.3))
    cylinder('/Knob/rotor/dial', 0.030, 0.024, 0.020, (0.06, 0.06, 0.06))
    grip = UsdGeom.Cube.Define(stage, '/Knob/rotor/grip')
    grip.CreateSizeAttr(1.0)
    grip.AddTranslateOp().Set(Gf.Vec3d(0.043, 0, 0))
    grip.AddScaleOp().Set(Gf.Vec3f(0.026, 0.018, 0.060))
    grip.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.8, 0.8)])
    UsdPhysics.CollisionAPI.Apply(grip.GetPrim())
    visual_copy(grip)
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/Knob/base_link/knob_hinge')
    joint.CreateBody0Rel().SetTargets(['/Knob/base_link'])
    joint.CreateBody1Rel().SetTargets(['/Knob/rotor'])
    joint.CreateAxisAttr('X')
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateLowerLimitAttr(0)
    joint.CreateUpperLimitAttr(90)
    joint_state = PhysxSchema.JointStateAPI.Apply(joint.GetPrim(), 'angular')
    joint_state.CreatePositionAttr(0)
    joint_state.CreateVelocityAttr(0)
    stage.GetRootLayer().Save()
    return str(path.resolve())


def prepare_stove_controls(resolved, output_dir):
    """Call before creating the environment; persist reloadable concrete configs."""
    controls = resolved.get('stove_controls', [])
    if not controls:
        return
    asset_path = write_knob_asset(Path(output_dir) / 'control_assets' / 'gas_knob.usda')
    objects = resolved['omnigibson_config']['objects']
    for control in controls:
        if any(obj['name'] == control['object_name'] for obj in objects):
            raise ValueError(f"Duplicate stove control name: {control['object_name']}")
        objects.append({'type': 'USDObject', 'name': control['object_name'], 'usd_path': asset_path,
                        'category': 'stove_knob', 'position': control['position_m'],
                        'orientation': control['orientation_xyzw'], 'fixed_base': True,
                        'visual_only': False, 'include_default_states': False,
                        'link_physics_materials': {'rotor': {'static_friction': 1.0, 'dynamic_friction': 0.8}}})


def initialize_stove_controls(env, controls, report):
    """Apply the declared rest state once, immediately after environment load.

    USD joint-state metadata alone is not a runtime initialization contract.
    Never call this during settling or when restoring an episode snapshot.
    Append evidence before writing so failed readback also remains diagnosable.
    """
    import torch
    for control in controls:
        knob = env.scene.object_registry('name', control['object_name'])
        if knob is None or knob.n_joints != 1:
            raise RuntimeError(f"Stove control requires one loaded joint: {control['object_name']}")
        degrees = float(control['initial_angle_deg'])
        if not math.isfinite(degrees) or abs(degrees) > 1e-6:
            raise ValueError('Initial stove knob angle must be 0 degrees (OFF)')
        positions = knob.get_joint_positions()
        velocities = knob.get_joint_velocities()
        entry = {'object_name': control['object_name'], 'requested_angle_deg': degrees,
                 'loaded_angle_deg': math.degrees(float(positions[0])),
                 'loaded_velocity_rad_s': float(velocities[0]), 'verified': False}
        report.append(entry)
        knob.set_joint_positions(torch.zeros_like(positions), drive=False)
        knob.set_joint_velocities(torch.zeros_like(velocities), drive=False)
        entry['initialized_angle_deg'] = math.degrees(float(knob.get_joint_positions()[0]))
        entry['initialized_velocity_rad_s'] = float(knob.get_joint_velocities()[0])
        entry['verified'] = (math.isfinite(entry['initialized_angle_deg'])
                             and abs(entry['initialized_angle_deg']) <= 1e-3
                             and math.isfinite(entry['initialized_velocity_rad_s'])
                             and abs(entry['initialized_velocity_rad_s']) <= 1e-6)
        if not entry['verified']:
            raise RuntimeError(f"Stove knob initial state readback failed: {entry}")


def bind_stove_controls(env, controls):
    """Use joint angle instead of native touch-to-toggle; updates every sim step."""
    from omnigibson.object_states import ToggledOn, HeatSourceOrSink
    bindings = []
    for control in controls:
        stove = env.scene.object_registry('name', control['stove_id'])
        knob = env.scene.object_registry('name', control['object_name'])
        if stove is None or knob is None or ToggledOn not in stove.states:
            raise RuntimeError(f"Stove control cannot bind native ToggledOn: {control['stove_id']}")
        if knob.n_joints != 1:
            raise RuntimeError(f"Stove knob must have one revolute joint: {knob.name}")
        if HeatSourceOrSink not in stove.states or not stove.states[HeatSourceOrSink].requires_toggled_on:
            raise RuntimeError(f"Stove heating is not gated by its toggle state: {stove.name}")
        state = stove.states[ToggledOn]
        state.set_value(False)
        # Keep the bound state instance: simulator's normal state update ordering
        # and heat-source dependency remain intact, including env.step()/sim.step().
        def update(state=state, knob=knob, control=control):
            value = valve_state(float(knob.get_joint_positions()[0]), state.get_value(),
                                control['on_angle_deg'], control['off_angle_deg'],
                                strict_on=control.get('on_angle_strict', False))
            if value != state.get_value():
                state.set_value(value)
        state._update = update
        bindings.append((control, knob, state))
    return bindings


def stove_control_report(bindings):
    return [{'stove_id': control['stove_id'], 'knob_object': knob.name,
             'joint_angle_deg': math.degrees(float(knob.get_joint_positions()[0])),
             'toggled_on': bool(state.get_value()), 'physical_rotation': True}
            for control, knob, state in bindings]


def verify_stove_controls(bindings):
    """Exercise real joints and native heating, then restore the whole sim state."""
    import torch
    import omnigibson as og
    from omnigibson.controllers.controller_base import ControlType
    from omnigibson.object_states import HeatSourceOrSink
    if not bindings:
        return []
    snapshot = og.sim.dump_state()
    results = []
    try:
        for control, knob, state in bindings:
            joint = next(iter(knob.joints.values()))
            collisions = list(knob.links['rotor'].collision_meshes.values())
            passive = joint.control_type == ControlType.NONE
            collision_enabled = bool(collisions) and all(mesh.collision_enabled for mesh in collisions)
            if not passive or not collision_enabled:
                raise RuntimeError(f'Knob {knob.name} must be passive and collision-enabled')
            heat = state.obj.states[HeatSourceOrSink]
            responses = []
            for degrees, expected in [(0, False), (45, True), (20, True), (0, False), (20, False), (0, False)]:
                knob.set_joint_positions(torch.tensor([math.radians(degrees)]))
                knob.set_joint_velocities(torch.zeros(1))
                og.sim.step()
                actual = math.degrees(float(knob.get_joint_positions()[0]))
                gas_on, heating_on = bool(state.get_value()), bool(heat.get_value())
                if gas_on != expected or heating_on != expected:
                    raise RuntimeError(f'Knob {knob.name} angle/heating verification failed at {degrees} deg')
                responses.append({'commanded_angle_deg': degrees, 'actual_angle_deg': actual,
                                  'toggled_on': gas_on, 'heating_on': heating_on})
            results.append({'stove_id': control['stove_id'], 'knob_object': knob.name,
                            'passive_joint': passive, 'collision_enabled': collision_enabled,
                            'joint_limits_rad': [float(joint.lower_limit), float(joint.upper_limit)],
                            'native_heating_gated_by_toggle': bool(heat.requires_toggled_on),
                            'angle_binding_verified': True, 'responses': responses,
                            'simulation_state_restored': True})
    finally:
        # Restore temperature as well as joints: preview must remain its original OFF state.
        og.sim.load_state(snapshot)
    return results
