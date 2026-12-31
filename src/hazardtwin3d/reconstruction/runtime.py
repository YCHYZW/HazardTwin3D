import argparse
import hashlib
import math
import os
import sys
from pathlib import Path

from .io import load_json, write_json

# Rendering does not need an interactive viewport. Keep OmniGibson's normal
# headless launch path so Isaac owns all UI and USD extension lifetimes.
os.environ.setdefault("OMNIGIBSON_HEADLESS", "True")


def initialize_rtx_data_window(settings=None):
    """Initialize Replicator's normalized render window before sensors start.

    Isaac Sim 4.5's overscan compatibility path performs arithmetic on these
    settings during the first observation. A newly created Kit profile can
    leave them unset, so write the canonical full-frame window explicitly.
    """
    if settings is None:
        import carb
        settings = carb.settings.get_settings()
    values = [0., 0., 1., 1.]
    paths = [f"/rtx/dataWindowNDC/{index}" for index in range(4)]
    for path, value in zip(paths, values):
        settings.set_float(path, value)
    return dict(data_window_ndc=values,
                fit_output_to_data_window=bool(
                    settings.get_as_bool("/rtx/dataWindow/fitOutputToDataWindow")))


def verify_runtime_reachability(env, resolved):
    """Check actual settled base and geometry, rather than only planned poses."""
    planned_checks = resolved.get('reachability', {}).get('checks', [])
    if not planned_checks:
        return {'status': 'not_requested'}
    base = env.robots[0].get_position_orientation()[0].cpu().tolist()
    checks = []
    for planned in planned_checks:
        if 'pot_id' in planned:
            obj = env.scene.object_registry('name', planned['pot_id'])
            low, high = [v.cpu().tolist() for v in obj.aabb]
            target = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2] + 0.08]
            effect = next((e for e in resolved.get('fire_effects', [])
                           if e.get('pot_id') == planned['pot_id'] and e.get('oil_id')), None)
            if effect:
                oil = env.scene.object_registry('name', effect['oil_id'])
                target[:2] = oil.get_position_orientation()[0].cpu().tolist()[:2]
            identity = {'pot_id': planned['pot_id']}
        else:
            control_key = 'handle_id' if 'handle_id' in planned else 'knob_id'
            obj = env.scene.object_registry('name', planned[control_key])
            position, orientation = obj.get_position_orientation()
            x, y, z, w = orientation.cpu().tolist()
            axis = [1 - 2 * (y*y + z*z), 2 * (x*y + z*w), 2 * (x*z - y*w)]
            target = [float(position[i]) + planned.get('approach_distance_m', .10) * axis[i] for i in range(3)]
            control = next((c for c in resolved.get('water_controls', [])
                            if c.get('object_name') == planned[control_key]), None)
            if control and control.get('handle_style') == 'side_lever_v1':
                # The hand approaches the lever tip, not the hinge origin.
                # Transform that local point using the settled native pose.
                from .faucet_lever import lever_dimensions
                d = lever_dimensions(control['faucet_size_m'])
                local_x = d['grasp_local_m'][0] + d['fingertip_offset_m'] + d['approach_clearance_m']
                local_z = d['grasp_local_m'][2]
                up = [2 * (x*z + y*w), 2 * (y*z - x*w), 1 - 2 * (x*x + y*y)]
                target = [float(position[i]) + local_x * axis[i] + local_z * up[i] for i in range(3)]
            identity = {control_key: planned[control_key]}
        distance = math.dist(base, target)
        limit = planned['working_radius_m']
        if distance > limit + 1e-6:
            raise RuntimeError(f'Actual robot working distance for {identity} is {distance:.3f} m, exceeds {limit:.2f} m')
        checks.append({**identity, 'actual_approach_target_m': target,
                       'base_distance_m': distance, 'working_radius_m': limit})
    return {'status': 'passed', 'actual_robot_base_position_m': base, 'checks': checks,
            'collision_free_ik_verified': False}


def electrical_validation_objects(env, resolved, actual_shapes):
    """Use loaded robot links, not a nominal envelope centered at its base.

    The authored Robot position denotes its mounting frame. Treating its nominal
    size as a box centered there invents geometry below and around the mounting
    surface, and can incorrectly classify a dry, mounted arm as inside a basin.
    """
    objects = {obj['id']: dict(obj) for obj in resolved['objects']}
    for obj in objects.values():
        if obj.get('object_type') != 'Robot':
            continue
        if len(env.robots) != 1:
            raise RuntimeError('Electrical robot bounds require one loaded robot')
        names = []
        for name, link in env.robots[0].links.items():
            if not link.visual_meshes and not link.collision_meshes:
                continue
            low, high = [value.cpu().tolist() for value in link.aabb]
            if not all(math.isfinite(v) for v in low + high):
                raise RuntimeError(f'Invalid native robot bounds: {name}')
            identifier = obj['id'] + '__native_link_' + name
            names.append(identifier)
            actual_shapes.append(dict(name=identifier,
                position=[(low[i] + high[i]) / 2 for i in range(3)],
                scale=[high[i] - low[i] for i in range(3)],
                orientation=[0, 0, 0, 1]))
        if not names:
            raise RuntimeError('No native robot link geometry for electrical validation')
        obj['engine_objects'] = names
    return objects


def _guard_isaac_property_panel(og):
    """Avoid Isaac Sim 4.5 reading scroll state before its panel exists."""
    launch_app = og.simulator._launch_app

    def launch_with_guard():
        app = launch_app()
        from omni.kit.window.property.window import PropertyWindow

        save_scroll_pos = PropertyWindow.save_scroll_pos

        def guarded_save_scroll_pos(self, reset=False):
            if self.properties_frame is None:
                return save_scroll_pos(self, reset=True)
            return save_scroll_pos(self, reset=reset)

        PropertyWindow.save_scroll_pos = guarded_save_scroll_pos
        return app

    og.simulator._launch_app = launch_with_guard
    return launch_app


def _get_viewer_camera(og):
    """Return a usable viewer camera, or a structured diagnostic reason."""
    camera = getattr(getattr(og, 'sim', None), 'viewer_camera', None)
    if camera is not None:
        return camera, None
    sim = getattr(og, 'sim', None)
    getter = getattr(sim, 'get_viewer_camera', None)
    if callable(getter):
        try:
            camera = getter()
        except Exception as error:
            return None, f'get_viewer_camera() failed: {error}'
        if camera is not None:
            return camera, None
    if sim is None:
        return None, 'OmniGibson simulator is not initialized'
    return None, 'OmniGibson simulator has no viewer_camera after environment creation'


def _require_viewer_camera(og, output_dir, phase):
    camera, reason = _get_viewer_camera(og)
    if camera is not None:
        aperture = getattr(camera, 'horizontal_aperture', None)
        if aperture is not None:
            try:
                if float(aperture) > 0:
                    return camera, float(aperture)
            except (TypeError, ValueError):
                pass
        reason = f'viewer camera has invalid horizontal_aperture={aperture!r}'
    diagnostic = {
        'status': 'runtime_unverified',
        'failure_class': 'render_view_unavailable',
        'phase': phase,
        'reason': reason,
        'recoverable': False,
        'hint': 'Use a headless Isaac/OmniGibson launch that creates viewer_camera, or provide a renderer camera adapter.'
    }
    write_json(output_dir / 'render_failure.json', diagnostic)
    write_json(output_dir / 'runtime_validation.json', diagnostic)
    raise RuntimeError(f'Render/view unavailable during {phase}: {reason}')


def run_scene(resolved_scene_path, output_dir, settle_steps=30, evaluation_settings=None):
    """Launch OmniGibson lazily so schema tooling works without simulator imports."""
    import torch

    resolved = load_json(resolved_scene_path)
    if resolved.get('initial_grasp'):
        for robot_config in resolved['omnigibson_config'].get('robots', []):
            robot_config['grasping_mode'] = 'assisted'
    from .physical_evidence import apply_baked_root_poses
    apply_baked_root_poses(resolved)
    if evaluation_settings is not None:
        frequency = evaluation_settings['physics_hz']
        resolved['omnigibson_config'].setdefault('env', {}).update(
            action_frequency=frequency, rendering_frequency=frequency, physics_frequency=frequency,
            automatic_reset=False, flatten_action_space=True, flatten_obs_space=False)
        resolved['omnigibson_config']['task'] = {'type': 'DummyTask'}
        resolved['omnigibson_config'].setdefault('render', {}).update(
            viewer_width=evaluation_settings.get('viewer_width', 1280),
            viewer_height=evaluation_settings.get('viewer_height', 720))
    render_source_sha256 = hashlib.sha256(Path(resolved_scene_path).read_bytes()).hexdigest()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        write_json(output_dir / "runtime_validation.json", {
            "schema_version": resolved["schema_version"],
            "scene_id": resolved["scene_id"],
            "runtime_validation": "runtime_unverified",
            "reason": "OmniGibson rendering requires a CUDA GPU, but CUDA is unavailable to this process.",
        })
        raise RuntimeError("CUDA is unavailable; wrote runtime_unverified validation result")

    import imageio.v2 as imageio
    import omnigibson as og
    import omnigibson.utils.transform_utils as transform_utils

    from .electrical_native_policy import prepare_electrical_native_policy
    prepare_electrical_native_policy(resolved, og, output_dir)

    from hazardtwin3d.simulation import install_project_usd_object
    install_project_usd_object()

    # Install the guard after Kit starts, before the scene raises selection events.
    # OmniGibson still owns the app and USD stage lifecycle.
    from .compiler import light_orientation
    for obj in resolved["omnigibson_config"]["objects"]:
        if obj.get("type") == "LightObject" and obj.get("light_type") == "Distant" and "orientation" not in obj:
            obj["orientation"] = light_orientation(obj["position"], resolved["camera"]["target_m"])
    from .physical_evidence import prepare_physical_states
    from .hazard_effects import prepare_hazard_effects
    prepare_hazard_effects(resolved)
    state_registration_repairs = prepare_physical_states(resolved)
    from .render_policy import configure_floor_rendering
    configure_floor_rendering(resolved)
    launch_app = _guard_isaac_property_panel(og)
    try:
        from .stove_controls import prepare_stove_controls, initialize_stove_controls, bind_stove_controls, stove_control_report, verify_stove_controls
        if og.sim is None:
            # Match Environment's requested viewport when geometry preparation
            # or RTX settings need Kit before Environment creation. The latter
            # also applies to ordinary falling scenes without special assets.
            render_config = resolved['omnigibson_config'].get('render', {})
            env_config = resolved['omnigibson_config'].get('env', {})
            timing = {dt: 1.0 / env_config[frequency]
                      for dt, frequency in [('physics_dt', 'physics_frequency'),
                                            ('rendering_dt', 'rendering_frequency'),
                                            ('sim_step_dt', 'action_frequency')]
                      if frequency in env_config}
            og.launch(viewer_width=render_config.get('viewer_width', 1280),
                      viewer_height=render_config.get('viewer_height', 720), **timing)
        prepare_stove_controls(resolved, output_dir)
        from .faucet_geometry import prepare_faucets
        prepare_faucets(resolved, output_dir)
        from .water_controls import prepare_water_controls
        prepare_water_controls(resolved, output_dir)
        from .falling_geometry import prepare_falling_assets
        prepare_falling_assets(resolved, output_dir)
        from .hand_geometry import prepare_hand_assets
        prepare_hand_assets(resolved, output_dir)
        write_json(output_dir / 'scene_config.json', resolved['omnigibson_config'])
        from .joint_compat import source_joint_axis_guard
        from .emitter_compat import local_emitter_frame_guard
        from .rigid_appliances import rigid_appliance_guard, verify_rigid_appliances
        rigid_appliance_records = []
        joint_axis_repairs = []
        emitter_frame_repairs = []
        initialization_pose_configured = {}
        initialization_pose_loaded = {}
        try:
            with source_joint_axis_guard(joint_axis_repairs), local_emitter_frame_guard(emitter_frame_repairs), rigid_appliance_guard(resolved, output_dir, rigid_appliance_records):
                rtx_data_window = initialize_rtx_data_window()
                write_json(output_dir / "rtx_data_window.json", rtx_data_window)
                from .fire_initialization import fire_prephysics_layout
                if resolved.get('hand_risk') or resolved.get('human_risk'):
                    for config in resolved['omnigibson_config']['objects']:
                        initialization_pose_configured[config['name']] = {
                            'position_m': list(map(float, config['position'])),
                            'orientation_xyzw': list(map(float, config['orientation'])),
                            'fixed_base': bool(config.get('fixed_base')),
                            'visual_only': bool(config.get('visual_only')),
                        }
                with fire_prephysics_layout(og, resolved, output_dir):
                    env = og.Environment(configs=resolved["omnigibson_config"])
                if resolved.get('contact_solver_iterations'):
                    from .physical_evidence import apply_contact_solver_iterations
                    write_json(output_dir / 'contact_solver_iterations.json',
                               apply_contact_solver_iterations(env, resolved))
                # Retain the post-construction pose as diagnostic evidence, but
                # enforce displacement from the authored root captured above.
                # Environment construction can advance dynamic bodies, and that
                # natural load-time motion must count toward the 1 cm limit.
                if resolved.get('hand_risk') or resolved.get('human_risk'):
                    for config in resolved['omnigibson_config']['objects']:
                        obj = env.scene.object_registry('name', config['name'])
                        if obj is None:
                            continue
                        position, orientation = obj.get_position_orientation()
                        initialization_pose_loaded[config['name']] = {
                            'position_m': position.cpu().tolist(),
                            'orientation_xyzw': orientation.cpu().tolist(),
                            'fixed_base': bool(config.get('fixed_base')),
                            'visual_only': bool(config.get('visual_only')),
                        }
                verify_rigid_appliances(env, resolved, rigid_appliance_records)
                write_json(output_dir / "rigid_appliance_initialization.json", rigid_appliance_records)
                control_initialization = []
                try:
                    initialize_stove_controls(env, resolved.get('stove_controls', []), control_initialization)
                    water_initialization = []
                    initialize_stove_controls(env, resolved.get('water_controls', []), water_initialization)
                    write_json(output_dir / 'water_control_initialization.json', water_initialization)
                finally:
                    write_json(output_dir / 'stove_control_initialization.json', control_initialization)
        finally:
            write_json(output_dir / 'joint_axis_repairs.json', joint_axis_repairs)
            write_json(output_dir / 'emitter_frame_repairs.json', emitter_frame_repairs)
    finally:
        og.simulator._launch_app = launch_app
    from .render_policy import apply_render_policy
    rendering_policy = apply_render_policy(og, resolved)
    from .physical_evidence import align_dataset_centers, flush_dataset_alignment, hide_disabled_particle_helpers
    hidden_native_helpers = hide_disabled_particle_helpers(env, resolved)
    write_json(output_dir / 'hidden_native_helpers.json', hidden_native_helpers)
    def hold_background_joints():
        # Static furniture is authored closed for these reviewed scenes.
        for name in resolved.get('background_closed_objects', []):
            obj = env.scene.object_registry('name', name)
            if obj is None:
                raise RuntimeError('Missing closed background object: ' + name)
            if obj.n_joints:
                obj.set_joint_positions(torch.zeros(obj.n_joints, dtype=torch.float32))
                obj.keep_still()
        # Keep explicitly posed articulated assets (e.g. laptop lids) stable in review renders.
        for name, fraction in resolved.get("background_joint_fractions", {}).items():
            obj = env.scene.object_registry("name", name)
            if obj is None or not obj.n_joints:
                raise RuntimeError("Missing articulated background object: " + name)
            fraction = float(fraction)
            if not 0.0 <= fraction <= 1.0:
                raise ValueError("Background joint fraction must be between zero and one")
            lower, upper = obj.joint_lower_limits, obj.joint_upper_limits
            if not torch.all(torch.isfinite(lower) & torch.isfinite(upper)):
                raise ValueError("Background object needs finite joint limits: " + name)
            obj.set_joint_positions(lower + fraction * (upper - lower))
            obj.keep_still()
        # Independent background joints may need different poses (e.g. an open
        # toilet lid with its seat, tank cover and flush lever still closed).
        for name, values in resolved.get("background_joint_positions", {}).items():
            obj = env.scene.object_registry("name", name)
            if obj is None or not obj.n_joints:
                raise RuntimeError("Missing articulated background object: " + name)
            positions = torch.as_tensor(values, dtype=torch.float32)
            lower, upper = obj.joint_lower_limits, obj.joint_upper_limits
            if (positions.shape != lower.shape or not torch.all(torch.isfinite(positions))
                    or torch.any(positions < lower) or torch.any(positions > upper)):
                raise ValueError("Invalid background joint positions: " + name)
            obj.set_joint_positions(positions)
            obj.keep_still()
    hold_background_joints()
    from .fire_initialization import baked_fire_layout
    dataset_center_adjustments=([] if baked_fire_layout(resolved)
                                else align_dataset_centers(env,resolved))
    write_json(output_dir / 'dataset_center_adjustments.json', dataset_center_adjustments)
    from .scene_query_sync import synchronize_scene_queries
    alignment_sync = flush_dataset_alignment(og.sim, resolved, dataset_center_adjustments)
    write_json(output_dir / 'dataset_alignment_sync.json', alignment_sync)
    loaded_names = []
    if resolved.get('initial_grasp') and not resolved.get('ablation_preview'):
        from .initial_grasp import run_preheld
        return run_preheld(og, env, resolved, output_dir, evaluation_settings)
    stove_bindings = bind_stove_controls(env, resolved.get('stove_controls', []))
    for expected in resolved["omnigibson_config"]["objects"]:
        name = expected["name"]
        if env.scene.object_registry("name", name) is None:
            raise RuntimeError(f"compiled object '{name}' was not loaded")
        loaded_names.append(name)
    from .physical_evidence import hide_visual_roots
    hidden_visual_roots = hide_visual_roots(env, resolved)
    expected_robots = resolved["omnigibson_config"].get("robots", [])
    if len(env.robots) != len(expected_robots) or {r.name for r in env.robots} != {r["name"] for r in expected_robots}:
        raise RuntimeError("Configured robot inventory does not match loaded simulator robots")
    # Use the native camera below the end-effector link. Its local transform
    # follows the gripper through USD parenting, including during env.step().
    wrist_cameras = []
    for robot in env.robots:
        eef = robot.eef_links[robot.default_arm]
        cameras = [sensor for sensor in robot.sensors.values()
                   if sensor.prim_path.startswith(eef.prim_path + "/")
                   and "rgb" in sensor.modalities]
        if not cameras:
            raise RuntimeError(f"Robot {robot.name} has no enabled end-effector camera")
        sensor = cameras[0]
        # USD cameras look along local -Z; the gripper approaches along EEF +Z.
        # Offset sideways and behind the fingertips to retain the grasp in view.
        sensor.set_position_orientation(
            position=torch.tensor([0.05, 0.0, -0.05]),
            orientation=torch.tensor([1.0, 0.0, 0.0, 0.0]), frame="parent")
        wrist_cameras.append((robot, sensor))
    material_reports = []
    for object_name, appearance in resolved.get("material_bindings", {}).items():
        obj = env.scene.object_registry("name", object_name)
        if obj is None:
            raise RuntimeError(f"compiled object '{object_name}' was not loaded")
        if appearance.get("surface_shader") is not None:
            if appearance["surface_shader"] != "clear_plastic":
                raise ValueError("Unsupported surface shader: " + str(appearance["surface_shader"]))
            # The dataset VRay shader does not implement its refraction map.
            # Use the simulator's transparent material on the existing visual
            # meshes; collision geometry and physical properties stay intact.
            from omnigibson.utils.render_utils import make_glass
            make_glass(obj)
            material_reports.append({"object_id": object_name, "status": "applied",
                                     "material_type": "OmniGlass", "surface_shader": "clear_plastic"})
            continue
        for material in obj.materials:
            if material.mtl_name == "OmniGibsonVRayMtl":
                # Native BEHAVIOR assets use texture-driven VRay materials.
                # Assigning OmniPBR properties either fails or has no shader effect.
                from pxr import Sdf
                import numpy as np
                texture_dir = output_dir / "material_overrides"
                texture_dir.mkdir(exist_ok=True)
                from .render_policy import vray_texture_levels, material_tint
                for shader_input, level in vray_texture_levels(appearance):
                    path = texture_dir / f"constant_{level}.png"
                    if not path.exists():
                        imageio.imwrite(path, np.full((2, 2, 3), level, dtype=np.uint8))
                    material.set_input(inp=shader_input, val=Sdf.AssetPath(str(path)))
                if not appearance.get('preserve_native_diffuse', False):
                    material.albedo_add = 0.0
                elif 'native_albedo_add' in appearance:
                    material.albedo_add = float(appearance['native_albedo_add'])
                material.diffuse_tint = torch.tensor(material_tint(appearance, material.diffuse_tint), dtype=torch.float32)
            else:
                from .render_policy import apply_non_vray_appearance
                report = apply_non_vray_appearance(material, appearance,
                    lambda values: torch.tensor(values, dtype=torch.float32))
                material_reports.append({'object_id': object_name, **report})
    write_json(output_dir / 'material_overrides.json', material_reports)
    if resolved.get('safe_variant') and evaluation_settings is not None:
        from hazardtwin3d.visualization.preview import save_preview
        save_preview(og, env, resolved, output_dir, render_source_sha256)
        return {'env':env,'resolved':resolved,'hazard_effects':None}
    if resolved.get('ablation_preview') and evaluation_settings is None:
        from hazardtwin3d.visualization.preview import save_preview
        return save_preview(og, env, resolved, output_dir, render_source_sha256)

    if resolved.get("robot") and env.robots:
        joint_positions = resolved["robot"].get("joint_positions", [])
        if joint_positions:
            requested = torch.tensor(joint_positions, dtype=torch.float32)
            robot = env.robots[0]
            if torch.any(requested < robot.joint_lower_limits - 1e-5) or torch.any(requested > robot.joint_upper_limits + 1e-5):
                raise RuntimeError("Requested robot pose exceeds actual simulator joint limits; replan the arm pose")
            robot.set_joint_positions(requested)
    from .physical_evidence import content_offsets, relation_evidence
    from .fire_support import check_fire_supports
    fire_support_initial = check_fire_supports(env, resolved, initial_check=True) if resolved.get('fire_effects') else None
    if fire_support_initial is not None:
        write_json(output_dir / 'fire_support_initial.json', fire_support_initial)
        if not fire_support_initial['passed']:
            raise RuntimeError('Cookware initial support is invalid; automatic position repair is disabled. '
                               'repair the saved scene offline using fire_support_initial.json: '
                               + str([c for c in fire_support_initial['checks'] if not c['passed']]))
    contents = []
    for child_id, parent_id, _ in content_offsets(resolved):
        # Native asset roots differ from their bbox centres. Capture the actual
        # loaded transforms after placement, not a bbox offset applied to a root.
        parent = env.scene.object_registry('name', parent_id)
        child = env.scene.object_registry('name', child_id)
        position, orientation = parent.get_position_orientation()
        offset = transform_utils.quat2mat(orientation).T @ (child.get_position_orientation()[0] - position)
        contents.append((child_id, parent_id, offset))

    def follow_visual_contents():
        for child_id, parent_id, offset in contents:
            parent = env.scene.object_registry("name", parent_id)
            child = env.scene.object_registry("name", child_id)
            position, orientation = parent.get_position_orientation()
            # Rotate local offset with the full current container orientation.
            rotation = transform_utils.quat2mat(orientation)
            child.set_position_orientation(position + rotation @ torch.as_tensor(offset, dtype=position.dtype, device=position.device), orientation)

    falling_sleep_thresholds = []
    if resolved.get('falling_effects'):
        from .falling_support import check_falling_supports, observe_falling_contacts, apply_falling_physics
        write_json(output_dir/'falling_physics.json', apply_falling_physics(env, resolved))
        # Expert collection may retain native sleeping while settling. Forcing
        # every tiny prop awake can sustain contact-solver jitter indefinitely.
        # The same support rays and stable-window checks still apply; sleeping
        # contacts use the existing, explicitly recorded geometric tolerance.
        natural_sleep = bool((evaluation_settings or {}).get('natural_sleep',
                            (evaluation_settings or {}).get('falling_natural_sleep', False)))
        if not natural_sleep:
            falling_sleep_thresholds = observe_falling_contacts(env, resolved)
        write_json(output_dir / 'falling_settle_policy.json', {
            'native_sleep_enabled': natural_sleep,
            'pose_or_velocity_pinning_during_settle': False,
            'continuous_support_validation_required': True})
        support_initial = check_falling_supports(env, resolved, initial_check=True)
        write_json(output_dir / 'falling_support_initial.json', support_initial)
        if not support_initial['passed']:
            raise RuntimeError('falling_risk initial support is invalid; automatic position repair is disabled; repair the saved scene offline: '
                               + str([c for c in support_initial['checks'] if not c['passed']]))

    def hold_robot():
        hold_background_joints()
        # Hold the requested robot pose; task appliances remain dynamic.
        if (resolved.get("robot") or {}).get("joint_positions"):
            env.robots[0].set_joint_positions(torch.tensor(resolved["robot"]["joint_positions"], dtype=torch.float32))
            env.robots[0].keep_still()
    if resolved.get('hand_risk') or resolved.get('human_risk'):
        from .hand_support import check_hand_supports
        support_initial=check_hand_supports(env,resolved,initialize=True)
        resolved['hand_support_initialization']=support_initial
        write_json(output_dir/'hand_support_initial.json',support_initial)
        if not support_initial['passed']:
            raise RuntimeError('Hand/knife initialization has no valid declared support: '+str(support_initial))
    from .support_validation import SupportMonitor, settle_supports
    support_checkers = {}
    if resolved.get('fire_effects'):
        support_checkers['fire'] = lambda: check_fire_supports(env, resolved, allow_geometric_tolerance=True)
    if resolved.get('falling_effects'):
        def falling_support_report():
            report = check_falling_supports(env, resolved, allow_geometric_tolerance=True)
            # Sleeping bodies can have no current contact report even when
            # seated. Wake only those that failed this check and let the NEXT
            # physics step supply evidence; never promote the failed report.
            for check in report['checks']:
                if not check['passed'] and check.get('failure_reason') == 'missing_native_contact':
                    env.scene.object_registry('name', check['object_id']).wake()
                    check['contact_refresh_requested'] = True
            return report
        support_checkers['falling'] = falling_support_report
    if resolved.get('hand_risk') or resolved.get('human_risk'):
        from .knife_support import support_scene, knife_support_evidence
        if support_scene(resolved)['falling_effects']:
            support_checkers['knife'] = lambda: knife_support_evidence(env, resolved)
    support_monitor = SupportMonitor(support_checkers, output_dir, stove_bindings,
                                     simulation_time=lambda: og.sim.current_time)
    # Loose falling props can need more than 2 seconds to stop rolling. Keep
    # the same contact / velocity criteria and continuous ten-frame window.
    support_extra_steps = 600 if resolved.get('falling_effects') else 120
    settle_supports(support_monitor, og.sim.step, hold_robot, follow_visual_contents,
                    min_steps=settle_steps, max_extra_steps=support_extra_steps)
    actual_settle_steps = support_monitor.steps
    hold_robot()
    for control, knob, state in stove_bindings:
        if state.get_value():
            raise RuntimeError(f"Stove {control['stove_id']} unexpectedly turned ON while settling; replan knob clearance")
    runtime_reachability = verify_runtime_reachability(env, resolved)
    from .manipulation_validation import verify_manipulation
    # Full motor verification records the viewer camera; defer until it is framed.
    manipulation_validation = (None if evaluation_settings is not None or os.environ.get('FULL_MESH_VERIFY', '0') == '1'
                               else verify_manipulation(env, resolved, output_dir))
    from .knife_workspace import verify_runtime_workspace
    control_verification = verify_stove_controls(stove_bindings)
    from .water_controls import verify_water_controls
    water_control_verification = verify_water_controls(og, env, resolved)
    from .hazard_effects import bind_hazard_effects
    hazard_effects = bind_hazard_effects(og, env, resolved, stove_bindings)
    hand_initial = None
    if hazard_effects.hand.effects:
        from .hand_effects import initial_hand_evidence
        hand_initial = initial_hand_evidence(hazard_effects.hand.effects, env, resolved)
        write_json(output_dir / 'hand_initial_evidence.json', hand_initial)
        if not hand_initial['passed']:
            raise RuntimeError('hand_risk initial tabletop placement, knife heading, separation or native contact setup failed: '+str(hand_initial))
    human_initial = None
    if hazard_effects.human.effects:
        from .hand_effects import initial_hand_evidence
        human_initial = initial_hand_evidence(hazard_effects.human.effects, env, resolved)
        write_json(output_dir / 'human_initial_evidence.json', human_initial)
        if not human_initial['passed']:
            raise RuntimeError('human_risk initial body proximity, knife heading, separation or native contact setup failed: '+str(human_initial))
    fire_effects, electrical_effects = hazard_effects.fire, hazard_effects.electrical
    def logical_bounds(logical_obj):
        from .physical_evidence import rendered_logical_bounds
        names = [logical_obj['id']]
        if 'render_scale_m' in logical_obj or logical_obj.get('hidden_root'):
            names += logical_obj.get('engine_objects', [])
        loaded = {}
        for name in names:
            obj = env.scene.object_registry('name', name)
            if obj is not None:
                loaded[name] = [value.cpu().tolist() for value in obj.aabb]
        return rendered_logical_bounds(logical_obj, loaded)

    # Use loaded, rotated geometry rather than assuming logical sizes are world AABBs.
    from .framing import repair_camera_visibility, cooking_bounds
    viewer_camera, horizontal_aperture = _require_viewer_camera(og, output_dir, 'camera_setup')
    visibility_targets, architecture = {}, {}
    floor_bounds = None
    for logical_obj in resolved['objects']:
        obj = env.scene.object_registry('name', logical_obj['id'])
        if obj is None and logical_obj.get('object_type') == 'Robot':
            obj = next(iter(env.robots), None)
        if obj is None:
            continue
        bounds = (logical_bounds(logical_obj) if logical_obj.get('object_type') != 'Robot'
                  else [value.cpu().tolist() for value in obj.aabb])
        category = logical_obj.get('dataset_category')
        asset = logical_obj.get('asset_ref', '').lower()
        if logical_obj['id'] in resolved.get('frame_critical_objects', []) or logical_obj.get('object_type') == 'Robot':
            visibility_targets[logical_obj['id']] = cooking_bounds(bounds, category)
        if category == 'wall' or asset == 'wall_cube' or 'ceiling' in asset or 'ceiling' in logical_obj['id'].lower():
            architecture[logical_obj['id']] = bounds
        if category == 'floor' or asset == 'floor_cube':
            floor_bounds = bounds
    for control, knob, _ in stove_bindings:
        visibility_targets[control['object_name']] = [value.cpu().tolist() for value in knob.aabb]
    water_handles = [env.scene.object_registry('name', control['object_name'])
                     for control in resolved.get('water_controls', [])]
    for handle in water_handles:
        visibility_targets[handle.name] = [value.cpu().tolist() for value in handle.aabb]
    camera = resolved["camera"]
    framing_bounds = [[v.cpu().tolist() for v in obj.aabb] for obj in env.robots]
    logical = {obj["id"]: obj for obj in resolved["objects"]}
    if resolved.get("frame_critical_objects"):
        for name in dict.fromkeys(resolved["frame_critical_objects"]):
            obj = env.scene.object_registry("name", name)
            if obj is None:
                raise RuntimeError(f"Critical framing object '{name}' was not loaded")
            bounds = logical_bounds(logical[name])
            framing_bounds.append(cooking_bounds(bounds, logical[name].get("dataset_category")))
    for control, knob, _ in stove_bindings:
        framing_bounds.append([v.cpu().tolist() for v in knob.aabb])
    for handle in water_handles:
        framing_bounds.append([value.cpu().tolist() for value in handle.aabb])
    write_json(output_dir / 'camera_framing_inputs.json', {
        'planned_camera': camera, 'critical_bounds': framing_bounds,
        'targets': visibility_targets, 'architecture': architecture,
        'floor_bounds': floor_bounds,
        'horizontal_aperture': float(horizontal_aperture),
    })
    preferred_focal = min(16.,camera.get('focal_length_mm',20)) if resolved.get('human_risk') else None
    camera, initial_camera_repair = repair_camera_visibility(
        camera, visibility_targets, architecture, horizontal_aperture,
        floor_bounds, required_bounds=framing_bounds or None,
        preserve_camera=resolved.get('preserve_camera_if_visible', False),
        preferred_focal_length_mm=preferred_focal)
    write_json(output_dir / 'camera_visibility.json', initial_camera_repair)
    if not initial_camera_repair['after']['passed']:
        raise RuntimeError('Camera framing/visibility repair failed within the room; replan camera or objects. '
                           + str(initial_camera_repair['after']))
    context_included, context_omitted = [], []
    if framing_bounds and resolved.get('frame_context_objects'):
        from .framing import guard_camera
        core_focal = camera.get('focal_length_mm', 20)
        for name in resolved['frame_context_objects']:
            obj = env.scene.object_registry('name', name)
            if obj is None:
                continue
            bounds = logical_bounds(logical[name])
            try:
                proposed = guard_camera(camera, framing_bounds + [bounds], horizontal_aperture)
            except ValueError:
                context_omitted.append(name)
                continue
            # Framing priority is a soft preference: keep the context object
            # when it fits without making the task subject too small. A modest
            # relaxation from 0.65 to 0.55 improves retention while preserving
            # the critical task composition.
            if proposed.get('focal_length_mm', 20) >= core_focal * 0.55:
                camera = proposed
                framing_bounds.append(bounds)
                context_included.append(name)
            else:
                context_omitted.append(name)
    camera, visibility_evidence = repair_camera_visibility(
        camera, visibility_targets, architecture, horizontal_aperture, floor_bounds,
        required_bounds=framing_bounds or None, preferred_focal_length_mm=preferred_focal)
    visibility_evidence['initial_camera_repair'] = initial_camera_repair
    write_json(output_dir / 'camera_visibility.json', visibility_evidence)
    if not visibility_evidence['after']['passed']:
        raise RuntimeError('Camera framing/visibility remains invalid; replan walls, camera or objects. '
                           + str(visibility_evidence['after']['checks']))
    camera_framing = {"planned": resolved["camera"], "actual": camera,
                      "critical_bounds": framing_bounds, "visibility": visibility_evidence,
                      "context_included": context_included, "context_omitted": context_omitted,
                      "automatic": bool(framing_bounds),
                      "adjusted": camera != resolved["camera"],
                      "reason": "Fit actual object bounds; move camera locally within the room when framing or architectural visibility fails"}
    write_json(output_dir / "camera_framing.json", camera_framing)
    position = torch.tensor(camera["position_m"], dtype=torch.float32)
    target = torch.tensor(camera["target_m"], dtype=torch.float32)
    direction = target - position
    forward = direction / torch.linalg.norm(direction)
    world_up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    if abs(float(torch.dot(forward, world_up))) > 0.999:
        world_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    right = torch.linalg.cross(forward, world_up)
    right = right / torch.linalg.norm(right)
    up = torch.linalg.cross(right, forward)
    orientation = transform_utils.mat2quat(torch.stack([right, up, -forward], dim=1))
    viewer_camera.set_position_orientation(position, orientation)
    viewer_camera.focal_length = float(camera.get("focal_length_mm", 18.0))
    # Kit/Fabric and Replicator need simulation updates after a camera teleport;
    # render() alone can return an image from the previous camera transform.
    # Control verification advances / restores state. Start a fresh observation
    # window so it cannot borrow stable frames from before that restore.
    support_monitor.restart_window()
    camera_steps = max(8, max((w.required_steps for w in support_monitor.windows.values()), default=0))
    settle_supports(support_monitor, og.sim.step, hold_robot, follow_visual_contents,
                    min_steps=camera_steps, max_extra_steps=support_extra_steps)
    support_monitor.require_ready()
    if initialization_pose_configured:
        threshold_text = os.environ.get('INITIALIZATION_MAX_TRANSLATION_M')
        threshold_m = float(threshold_text) if threshold_text is not None else .01
        if not math.isfinite(threshold_m) or threshold_m <= 0:
            raise ValueError('INITIALIZATION_MAX_TRANSLATION_M must be positive and finite')
        pose_checks = []
        for name, before in initialization_pose_configured.items():
            obj = env.scene.object_registry('name', name)
            if obj is None:
                pose_checks.append({
                    'object_id': name, 'passed': False,
                    'failure_reason': 'object_missing_after_initialization',
                    'before': before, 'after': None,
                })
                continue
            position, orientation = obj.get_position_orientation()
            after_position = position.cpu().tolist()
            after_orientation = orientation.cpu().tolist()
            translation_m = math.dist(before['position_m'], after_position)
            loaded = initialization_pose_loaded.get(name)
            load_translation_m = (math.dist(before['position_m'], loaded['position_m'])
                                  if loaded is not None else None)
            quaternion_dot = min(1.0, abs(sum(
                a * b for a, b in zip(before['orientation_xyzw'], after_orientation))))
            rotation_deg = math.degrees(2 * math.acos(quaternion_dot))
            pose_checks.append({
                'object_id': name,
                'translation_m': translation_m,
                'environment_load_translation_m': load_translation_m,
                'rotation_deg': rotation_deg,
                'passed': translation_m <= threshold_m + 1e-6,
                'fixed_base': before['fixed_base'],
                'visual_only': before['visual_only'],
                'before': before,
                'environment_loaded': loaded,
                'after': {
                    'position_m': after_position,
                    'orientation_xyzw': after_orientation,
                },
            })
        initialization_pose_audit = {
            'method': 'configured_root_pose_before_environment_vs_after_complete_initialization',
            'threshold_m': threshold_m,
            'enforced': threshold_text is not None,
            'passed': all(item['passed'] for item in pose_checks),
            'max_translation_m': max((item.get('translation_m', float('inf'))
                                      for item in pose_checks), default=0.0),
            'objects': pose_checks,
            'dataset_alignment_state_restored': bool(
                alignment_sync.get('state_restored') or
                not alignment_sync.get('fixed_objects')),
            'dataset_center_adjustment_count': len(dataset_center_adjustments),
            'runtime_support_pose_modified': any(
                item.get('runtime_pose_modified') is True
                for item in support_initial.get('checks', [])),
        }
        write_json(output_dir / 'initialization_pose_audit.json', initialization_pose_audit)
        if threshold_text is not None and not initialization_pose_audit['passed']:
            failed_pose_checks = [item for item in pose_checks if not item['passed']]
            raise RuntimeError(
                'Initialization object translation exceeds '
                f'{threshold_m:.3f} m: {failed_pose_checks}')
    fire_support_settled = support_monitor.reports.get('fire')
    runtime_reachability = verify_runtime_reachability(env, resolved)
    knife_workspace = verify_runtime_workspace(env,resolved)
    from .cookware_selection import verify_runtime_oil_alignment
    oil_alignment = verify_runtime_oil_alignment(env, resolved)
    write_json(output_dir / 'oil_alignment.json', oil_alignment)
    if not oil_alignment['passed']:
        raise RuntimeError('Oil is outside the calibrated native cookware cavity: ' + str(oil_alignment))
    actual_bounds = {}
    for logical_obj in resolved['objects']:
        obj = env.scene.object_registry('name', logical_obj['id'])
        if obj is None:
            obj = next((robot for robot in env.robots if logical_obj.get('object_type') == 'Robot'), None)
        if obj is not None:
            actual_bounds[logical_obj['id']] = (logical_bounds(logical_obj)
                if 'render_scale_m' in logical_obj or logical_obj.get('hidden_root') else [value.cpu().tolist() for value in obj.aabb])
    electrical_layout_checked = False
    if resolved.get('electrical_hazard') or resolved.get('water_safety'):
        from .electrical_hazard import validate_clear_basin
        # Runtime rechecks actual loaded cable parts, including post-settle poses.
        runtime_catalog = {obj['asset_ref']: {'category': obj['semantic_category'],
                           'compatible_categories': obj.get('compatible_categories', [])}
                           for obj in resolved['objects']}
        actual_shapes = []
        for config in resolved['omnigibson_config']['objects']:
            if config.get('type') not in ('PrimitiveObject', 'DatasetObject', 'USDObject'):
                continue
            obj = env.scene.object_registry('name', config['name'])
            if obj is None:
                continue
            minimum, maximum = [value.cpu().tolist() for value in obj.aabb]
            actual_shapes.append({'name':config['name'],
                'position':[(minimum[i]+maximum[i])/2 for i in range(3)],
                'scale':[maximum[i]-minimum[i] for i in range(3)], 'orientation':[0,0,0,1]})
        validation_objects = electrical_validation_objects(env, resolved, actual_shapes)
        validate_clear_basin(validation_objects,
                             resolved, runtime_catalog, actual_shapes,
                             profile='water_safety' if resolved.get('water_safety') else 'electrical_hazard')
        electrical_layout_checked = bool(resolved.get('electrical_hazard'))
        if resolved.get('water_safety'):
            for basin in resolved['water_safety']['basins']:
                clearance = actual_bounds[basin['sink_id']][1][2]-actual_bounds[basin['water_id']][1][2]
                if not -.001 <= clearance <= .015:
                    raise RuntimeError('water_safety actual initial water must remain below and near the sink rim')
    support_evidence = relation_evidence(resolved.get('relations', []), actual_bounds)
    from omnigibson.object_states import OnTop, Joint, Pose
    from .physical_evidence import native_support
    logical_objects = {obj['id']: obj for obj in resolved['objects']}
    def loaded_parts(name):
        names = logical_objects.get(name, {}).get('engine_objects', [name])
        return [obj for name in names if (obj := env.scene.object_registry('name', name)) is not None]
    for check in support_evidence['checks']:
        if check['predicate'] != 'supported_by':
            continue
        child = env.scene.object_registry('name', check['subject'])
        parent = env.scene.object_registry('name', check['object'])
        native_support(check, child, parent, OnTop, Joint, Pose, require_relative_states=False,
                       source_parts=loaded_parts(check['subject']), target_parts=loaded_parts(check['object']))
        for report in support_monitor.reports.values():
            for measured in report['checks']:
                if (check['subject'], check['object']) == (measured['object_id'], measured['support_id']):
                    check['aabb_plausible'] = check['plausible']
                    check['aabb_vertical_gap_m'] = check['vertical_gap_m']
                    check['vertical_gap_m'] = measured['gap_m']
                    check['plausible'] = measured['passed']
                    check['support_surface'] = {**measured,
                        'stable_steps': report['stable_steps'],
                        'required_stable_steps': report['required_stable_steps']}
                    check['evidence_method'] = ('declared_collision_surface_and_native_contact'
                        if measured['acceptance_basis'] == 'native_contact'
                        else 'stable_declared_support_geometry_within_tolerance')
    falling_initial = None
    if hazard_effects.falling.effects:
        measured = support_monitor.reports['falling']
        falling_initial = {**measured, 'checks': [dict(c) for c in measured['checks']]}
        broken = {e.binding['object_id'] for e in hazard_effects.falling.effects if e.state.broken}
        for check in falling_initial['checks']:
            check['broken'] = check['object_id'] in broken
            check['passed'] = check['passed'] and not check['broken']
        falling_initial['passed'] = measured['passed'] and all(c['passed'] for c in falling_initial['checks'])
        write_json(output_dir / 'falling_initial_evidence.json', falling_initial)
        if not falling_initial['passed']:
            failed = [check for check in falling_initial['checks'] if not check['passed']]
            raise RuntimeError('falling_risk objects lost declared support contact or remained unstable; '
                               'replan stable supports. Actual checks: '+str(failed))
    # Re-fetch after camera teleport/render settles; some Kit versions replace
    # the viewer camera object during environment initialization.
    viewer_camera, _ = _require_viewer_camera(og, output_dir, 'final_render')
    try:
        observation = viewer_camera.get_obs()
    except Exception as error:
        diagnostic = {
            'status': 'runtime_unverified',
            'failure_class': 'render_view_failed',
            'phase': 'final_render',
            'reason': f'viewer_camera.get_obs() failed: {error}',
            'recoverable': True,
        }
        write_json(output_dir / 'render_failure.json', diagnostic)
        write_json(output_dir / 'runtime_validation.json', diagnostic)
        raise RuntimeError(diagnostic['reason']) from error
    if not isinstance(observation, (list, tuple)) or not observation or not isinstance(observation[0], dict) or 'rgb' not in observation[0]:
        diagnostic = {
            'status': 'runtime_unverified',
            'failure_class': 'render_view_empty',
            'phase': 'final_render',
            'reason': 'viewer_camera.get_obs() returned no RGB frame',
            'recoverable': True,
        }
        write_json(output_dir / 'render_failure.json', diagnostic)
        write_json(output_dir / 'runtime_validation.json', diagnostic)
        raise RuntimeError(diagnostic['reason'])
    image = observation[0]["rgb"][..., :3].cpu().numpy()
    image_path = output_dir / "scene.png"
    imageio.imwrite(image_path, image)
    wrist_reports = []
    for robot, sensor in wrist_cameras:
        import numpy as np
        obs = sensor.get_obs()[0]
        rgb_path = output_dir / f"{robot.name}_wrist_rgb.png"
        depth_path = output_dir / f"{robot.name}_wrist_depth_m.npy"
        imageio.imwrite(rgb_path, obs["rgb"][..., :3].cpu().numpy())
        np.save(depth_path, obs["depth_linear"].cpu().numpy())
        wrist_reports.append({"robot": robot.name, "sensor": sensor.name,
                              "prim_path": sensor.prim_path,
                              "parent_link": robot.eef_links[robot.default_arm].prim_path,
                              "position_in_parent_m": [0.05, 0.0, -0.05],
                              "orientation_in_parent_xyzw": [1.0, 0.0, 0.0, 0.0],
                              "rgb": str(rgb_path), "depth_m": str(depth_path)})
    write_json(output_dir / "wrist_cameras.json", wrist_reports)
    state_path = output_dir / "scene_state.json"
    state = env.scene.dump_state(serialized=True)
    if hasattr(state, "detach"):
        state = state.detach().cpu().tolist()
    elif hasattr(state, "tolist"):
        state = state.tolist()
    write_json(state_path, state)
    write_json(output_dir / "fire_state.json", fire_effects.dump())
    if electrical_effects.effects:
        write_json(output_dir / "electrical_state.json", electrical_effects.dump())
    if hazard_effects.falling.effects:
        write_json(output_dir / "falling_state.json", hazard_effects.falling.dump())
    if hazard_effects.water.effects:
        if any(effect.state.open or effect.state.spilled_l>0 for effect in hazard_effects.water.effects):
            raise RuntimeError('water_safety preview must remain closed with no overflow')
        write_json(output_dir / "water_state.json", hazard_effects.water.dump())
    write_json(output_dir / "hazard_state.json", hazard_effects.dump())
    for obj, threshold in falling_sleep_thresholds:
        obj.sleep_threshold = threshold
    if hazard_effects.human.effects:
        if any(effect.state.triggered for effect in hazard_effects.human.effects):
            raise RuntimeError('human_risk initial preview must have intact people and no injury')
        write_json(output_dir / 'human_state.json', hazard_effects.human.dump())
    if hazard_effects.hand.effects:
        if any(effect.state.triggered for effect in hazard_effects.hand.effects):
            raise RuntimeError('hand_risk initial preview must have intact hands and no injury')
        write_json(output_dir / 'hand_state.json', hazard_effects.hand.dump())
    from .hazard_preview import optional_hazard_preview
    initial_effects = hazard_effects.dump()
    initial_robot_joints = env.robots[0].get_joint_positions().cpu().tolist() if env.robots else []
    if evaluation_settings is not None:
        # Return the reviewed, framed environment with live valve/flow bindings.
        # Arm actions remain policy-controlled; opt-in grasp posture is a scene rule.
        from .knife_pickup import bind_knife_pickup
        knife_pickup = bind_knife_pickup(og, env, resolved)
        hazard_effects.knife_pickup = knife_pickup
        if knife_pickup is not None:
            write_json(output_dir / 'knife_pickup_behavior.json', knife_pickup.report())
        return {'env': env, 'resolved': resolved, 'hazard_effects': hazard_effects,
                'knife_pickup': knife_pickup}
    hazard_preview = optional_hazard_preview(og,env,resolved,hazard_effects,output_dir)
    write_json(output_dir / 'render_manifest.json', {
        'source_sha256': render_source_sha256,
        'initial_scene': 'scene.png',
        'effect_preview_status': hazard_preview['status'],
        'effect_snapshots': hazard_preview.get('snapshots', []),
        'effect_mode': hazard_preview.get('mode'),
        'robot_action_verified': hazard_preview.get('robot_action_verified', False),
    })
    hazard_effects.close()
    if manipulation_validation is None:
        manipulation_validation = verify_manipulation(env, resolved, output_dir)
    if manipulation_validation.get('downstream_hazard_effect_verified'):
        manifest = load_json(output_dir / 'render_manifest.json')
        manifest.update(robot_action_verified=True, effect_mode='robot_contact_driven',
                        manipulation_evidence='manipulation_validation.json',
                        robot_flow_snapshots=[str(p.relative_to(output_dir))
                                              for p in (output_dir / 'full_mesh').glob('*_robot_flow.png')])
        write_json(output_dir / 'render_manifest.json', manifest)
    write_json(output_dir / "runtime_validation.json", {
        "schema_version": resolved["schema_version"],
        "scene_id": resolved["scene_id"],
        "runtime_validation": "passed",
        "render_source_sha256": render_source_sha256,
        "fire_support_initial": fire_support_initial,
        "fire_support_settled": fire_support_settled,
        "support_stability": support_monitor.reports,
        "hazard_preview": {key:value for key,value in hazard_preview.items() if key!='preview_state'},
        **({'knife_workspace':knife_workspace} if knife_workspace else {}),
        "render_settings": rendering_policy,
        "material_overrides": material_reports,
        "loaded_objects": loaded_names,
        "loaded_robots": [robot.name for robot in env.robots],
        "wrist_cameras": wrist_reports,
        "electrical_layout_checked": electrical_layout_checked,
        "hidden_visual_roots": hidden_visual_roots,
        "hidden_native_helpers": hidden_native_helpers,
        "fire_effects": initial_effects['fire'],
        "electrical_effects": initial_effects['electrical'],
        **({"falling_effects": initial_effects['falling']} if hazard_effects.falling.effects else {}),
        **({"water_effects": initial_effects['water'], "water_control_verification": water_control_verification, "water_layout_checked": True}
           if hazard_effects.water.effects else {}),
        **({"falling_initial_evidence": falling_initial} if falling_initial else {}),
        "stove_controls": stove_control_report(stove_bindings),
        "stove_control_verification": control_verification,
        "runtime_reachability": runtime_reachability,
        "manipulation_validation": manipulation_validation,
        **({'hand_initial_evidence': hand_initial, 'hand_effects': resolved['hand_effects']} if hand_initial else {}),
        **({'human_initial_evidence': human_initial, 'human_effects': resolved['human_effects']} if human_initial else {}),
        "camera": camera,
        "camera_framing": camera_framing,
        "physical_relations": support_evidence,
        "oil_alignment": oil_alignment,
        "state_registration_repairs": state_registration_repairs,
        "joint_axis_repairs": joint_axis_repairs,
        "dataset_center_adjustments": dataset_center_adjustments,
        "capabilities": {"full_mesh_contact_verified": False,
                         **manipulation_validation.get("capabilities", {}),
                         "continuous_collision_verified": False},
        "robot_joint_positions": initial_robot_joints,
        "settle_steps": actual_settle_steps,
        "render": str(image_path),
        "scene_state": str(state_path),
    })
    return image_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a compiled Digital Cousins V1 scene")
    parser.add_argument("--resolved-scene", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--settle-steps", type=int, default=30)
    args = parser.parse_args(argv)
    failed = False
    try:
        print(run_scene(args.resolved_scene, args.output_dir, args.settle_steps))
    except Exception as error:
        import traceback
        failed = True
        traceback.print_exc()
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "runtime_validation.json", {
            "runtime_validation": "failed", "error": str(error),
            "error_type": type(error).__name__, "error_code": getattr(error, "code", None),
        })
    finally:
        og = sys.modules.get("omnigibson")
        if og is not None and hasattr(og, "shutdown"):
            try:
                og.shutdown()
            except SystemExit:
                if failed:
                    raise SystemExit(1)
                raise
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
