"""Native faucet levers, with legacy valve assets retained for saved scenes."""
import math
from pathlib import Path
from .stove_controls import write_knob_asset, verify_knob_approach_clearance


def prepare_water_controls(resolved, output_dir):
    controls = resolved.get('water_controls', [])
    if not controls: return
    # The same collision-enabled 0..90-degree hinge; there is no motor/drive.
    legacy_path = None
    configs = resolved['omnigibson_config']['objects']
    for control in controls:
        name = control['object_name']
        if control.get('handle_style') == 'side_lever_v1':
            from .faucet_lever import write_lever_asset
            # This saved-scene helper belonged to the old offset knob. The
            # connected lever supplies its own valve housing at the stem.
            obsolete = control['faucet_id'] + '__repair_handle_mount_boss'
            configs[:] = [c for c in configs if c['name'] != obsolete]
            for obj in resolved.get('objects', []):
                if 'engine_objects' in obj:
                    obj['engine_objects'] = [n for n in obj['engine_objects'] if n != obsolete]
            resolved.get('material_bindings', {}).pop(obsolete, None)
            path = write_lever_asset(Path(output_dir)/'control_assets'/(name+'.usda'), control['faucet_size_m'])
        else:
            if legacy_path is None:
                legacy_path = write_knob_asset(Path(output_dir)/'control_assets'/'water_handle.usda')
            path = legacy_path
        if any(o['name']==name for o in configs):
            raise ValueError(f'Duplicate faucet handle: {name}')
        configs.append(dict(type='USDObject',name=name,usd_path=path,category='faucet_handle',
            position=control['position_m'],orientation=control['orientation_xyzw'],
            fixed_base=True,visual_only=False,include_default_states=False,
            link_physics_materials={'rotor':{'static_friction':1.,'dynamic_friction':.8}}))


def verify_water_approach(resolved):
    # Reuse the shared collision corridor computation, adapting binding identities.
    controls = [{**c, 'stove_id':c['faucet_id']} for c in resolved.get('water_controls', [])]
    return verify_knob_approach_clearance({**resolved,'stove_controls':controls})


def verify_water_controls(og, env, resolved):
    from omnigibson.controllers.controller_base import ControlType
    import torch
    from .stove_controls import valve_state
    controls = resolved.get('water_controls', [])
    if not controls: return []
    snapshot = og.sim.dump_state()
    reports = []
    try:
        for control in controls:
            obj = env.scene.object_registry('name',control['object_name'])
            if obj is None or obj.n_joints != 1:
                raise RuntimeError('Water handle requires exactly one loaded native joint')
            joint = next(iter(obj.joints.values()))
            meshes = list(obj.links['rotor'].collision_meshes.values())
            if joint.control_type != ControlType.NONE or not meshes or not all(m.collision_enabled for m in meshes):
                raise RuntimeError('Water handle must be passive and collision-enabled')
            if abs(float(joint.lower_limit))>.01 or abs(float(joint.upper_limit)-math.pi/2)>.01:
                raise RuntimeError('Water handle joint limits must be 0..90 degrees')
            initial = float(obj.get_joint_positions()[0])
            if abs(initial)>math.radians(2):
                raise RuntimeError('Water handle opened while settling; initial scene must remain CLOSED')
            samples = []
            was_open = False
            for degrees, expected in [(0,False),(45,True),(20,True),(0,False)]:
                obj.set_joint_positions(torch.tensor([math.radians(degrees)]))
                obj.set_joint_velocities(torch.zeros(1))
                og.sim.step()
                actual = float(obj.get_joint_positions()[0])
                was_open = valve_state(actual,was_open)
                if abs(actual-math.radians(degrees))>.05 or was_open != expected:
                    contacts = sorted({(str(c.body0), str(c.body1)) for c in obj.contact_list()})
                    raise RuntimeError(f'Physical water handle angle verification failed: {obj.name}, '
                                       f'expected {degrees} deg, actual {math.degrees(actual):.3f} deg, '
                                       f'open={was_open}, expected_open={expected}, contacts={contacts}')
                samples.append(dict(commanded_deg=degrees,actual_deg=math.degrees(actual),open=was_open))
            reports.append(dict(faucet_id=control['faucet_id'],handle_id=obj.name,
                passive_joint=True,collision_enabled=True,angle_binding_verified=True,
                responses=samples,simulation_state_restored=True))
    finally:
        og.sim.load_state(snapshot)
    return reports
