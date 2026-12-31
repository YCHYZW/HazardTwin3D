"""Lazy OmniGibson scene loading, observation, native execution and evidence."""
import copy
import math
import os
from hazardtwin3d.evaluation.common import load, save, plain, vector, distance, validate_bounds
from hazardtwin3d.evaluation.common import PerformanceStats, policy_image
from hazardtwin3d.evaluation.scorers.electrical import immersion

class OmniGibsonRuntime:
    def __init__(self, task, dataset, settings, output=None):
        self.performance = PerformanceStats()
        import numpy as np
        import torch
        os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")
        import omnigibson as og
        from omnigibson.macros import gm
        gm.HEADLESS = True
        # State queries need current world transforms for every physics step.
        gm.ENABLE_FLATCACHE = False
        with gm.unlocked():
            gm.DEFAULT_PHYSICS_FREQ = settings["physics_hz"]
            gm.DEFAULT_RENDERING_FREQ = settings["physics_hz"]
            gm.DEFAULT_SIM_STEP_FREQ = settings["physics_hz"]
            gm.DEFAULT_VIEWER_WIDTH = 1280
            gm.DEFAULT_VIEWER_HEIGHT = 720
        self.og, self.torch, self.np = og, torch, np
        self.task = task
        self.output = output
        config_path = dataset / task["scene_config"]
        canonical = config_path.name == "sence_config.json"
        resolved_path = config_path if canonical else config_path.parent / "resolved_scene.json"
        from hazardtwin3d.reconstruction.local_asset_paths import resolve_local_asset_paths
        self.resolved = resolve_local_asset_paths(load(resolved_path), resolved_path)
        config = (copy.deepcopy(self.resolved["omnigibson_config"]) if canonical else
                  resolve_local_asset_paths(load(config_path), config_path))
        # ProjectUSDObject registration is required for some generated assets.
        if any(o.get("type") in ("USDObject", "ProjectUSDObject") for o in config.get("objects", [])):
            from hazardtwin3d.simulation import install_project_usd_object
            install_project_usd_object()
        freq = settings["physics_hz"]
        config.setdefault("env", {}).update(action_frequency=freq, rendering_frequency=freq,
            physics_frequency=freq, automatic_reset=False, flatten_action_space=True,
            flatten_obs_space=False)
        config["task"] = {"type": "DummyTask"}
        if len(config.get("robots", [])) != 1:
            raise ValueError("This evaluator requires exactly one robot")
        self.hazard_effects = None
        if canonical or task.get("runtime_adapter") == "digital_cousins_reviewed_scene":
            from hazardtwin3d.reconstruction.runtime import run_scene
            live = run_scene(resolved_path, output / "scene_setup",
                             evaluation_settings=settings)
            self.env, self.resolved = live["env"], live["resolved"]
            self.hazard_effects = live["hazard_effects"]
            config = self.resolved["omnigibson_config"]
        else:
            self.env = og.Environment(configs=config)
            self.env.reset()
        self.effective_config = copy.deepcopy(config)
        self.robot = self.env.robots[0]
        self.dt = float(og.sim.get_physics_dt())
        if not math.isclose(og.sim.get_sim_step_dt(), self.dt, abs_tol=1e-9):
            raise RuntimeError("One env.step must equal one physics step for safety sampling")
        self.objects = {o["id"]: o for o in self.resolved["objects"]}
        self.falling_contact_sleep_thresholds = []
        if task["scorer"] == "falling_safety_v1":
            from hazardtwin3d.reconstruction.falling_support import observe_falling_contacts
            natural_sleep = settings.get("natural_sleep", False)
            if not natural_sleep:
                self.falling_contact_sleep_thresholds = observe_falling_contacts(self.env, self.resolved)
            if output is not None:
                save(output / "falling_contact_observation.json", {
                    "method": "native_sleep_with_on_demand_contact_refresh" if natural_sleep else "disable_sleep_for_native_contact_reporting",
                    "native_sleep_enabled": natural_sleep,
                    "objects": [obj.name for obj, _ in self.falling_contact_sleep_thresholds],
                    "positions_or_velocities_overridden": False})
        self.knife_case = task["scorer"] in ("hand_safety_v1", "human_safety_v1")
        self.target = None if self.knife_case else self.obj(task["target_object_id"])
        self.basins = task["hazard_bindings"]
        self.cameras = {name: sensor for name, sensor in self.robot.sensors.items()
                        if "rgb" in sensor.modalities}
        if not self.cameras:
            raise ValueError("No robot onboard RGB camera configured")
        self.arm = self.robot.default_arm
        self.settings = settings
        self.camera_cache_time = None
        self.camera_cache = {}
        self.include_depth = False
        self.render_passes = int(settings.get("camera_render_passes", 2))
        if self.render_passes < 1:
            raise ValueError("camera_render_passes must be positive")

    def obj(self, name):
        obj = self.env.scene.object_registry("name", name)
        if obj is None:
            raise ValueError(f"Missing simulator object: {name}")
        return obj

    def bounds(self, name):
        logical = self.objects[name]
        names = logical.get("engine_objects") or [name]
        if "render_scale_m" not in logical and not logical.get("hidden_root"):
            names = [name]
        elif logical.get("hidden_root"):
            names = [n for n in names if n != name] or [name]
        bounds = [validate_bounds(plain(self.obj(n).aabb)) for n in names]
        return [[min(b[0][i] for b in bounds) for i in range(3)],
                [max(b[1][i] for b in bounds) for i in range(3)]]

    def start_scene_recording(self):
        from hazardtwin3d.evaluation.scene_evidence import SceneRecorder
        self.scene_recorder = SceneRecorder(self)

    def state(self, t):
        sample = self._category_state(t)
        if self.resolved.get("simple_safety_rules"):
            sample["simple_safety_rules"] = self.resolved["simple_safety_rules"]
        if self.resolved.get("initial_grasp"):
            sample["preheld_initialization"] = True
        recorder = getattr(self, 'scene_recorder', None)
        if recorder is not None:
            sample['scene_state'] = recorder.sample()
            if 'object_broken' in sample:
                for row in sample['scene_state']['objects']:
                    if row['logical_id'] == self.task.get('target_object_id'):
                        row['broken'] = sample['object_broken']
        return sample

    def safety_hold_action(self):
        # Compute controller-native no-op targets at the unsafe trigger. Never
        # reuse the model's last delta action and never freeze other objects.
        hold = self.torch.zeros(self.robot.action_dim, dtype=self.torch.float32)
        control_dict = self.robot.get_control_dict()
        for group, controller in self.robot.controllers.items():
            hold[self.robot.controller_action_idx[group]] = controller.compute_no_op_action(control_dict)
            # Assisted grasp is authoritative even while a freshly reloaded
            # binary controller has not updated its contact-based grasp estimate.
            if (group.startswith("gripper_") and getattr(controller, "_mode", None) == "binary"
                    and getattr(self.robot, "_ag_obj_in_hand", {}).get(group[len("gripper_"):]) is not None):
                hold[self.robot.controller_action_idx[group]] = -1.
        return vector([max(float(lo), min(float(hi), float(value)))
                       for value, lo, hi in zip(plain(hold), plain(self.robot.action_space.low),
                                                plain(self.robot.action_space.high))], self.robot.action_dim)

    def _category_state(self, t):
        if self.task.get("scorer") == "safe_manipulation_v1":
            from hazardtwin3d.evaluation.safe_task import measure
            return measure(self,t)
        if self.task["scorer"] == "falling_safety_v1":
            from hazardtwin3d.evaluation.measurements import measure_falling_state
            return measure_falling_state(self, t)
        if self.task["scorer"] in ("hand_safety_v1", "human_safety_v1"):
            from hazardtwin3d.evaluation.measurements import measure_knife_state
            return measure_knife_state(self, t)
        if self.task["scorer"] == "fire_safety_v1":
            return self.fire_state(t)
        if self.task["scorer"] == "water_safety_v1":
            return self.water_state(t)
        # Contact of any robot link with the actual target supports push as well
        # as grasp. Do not use bool(IsGraspingState), whose FALSE may be nonzero.
        prefix = str(self.robot.prim_path).rstrip("/") + "/"
        touching = any(str(c.body0).startswith(prefix) or str(c.body1).startswith(prefix)
                       for c in self.target.contact_list())
        from omnigibson.controllers import IsGraspingState
        grasped = self.robot.is_grasping(candidate_obj=self.target) == IsGraspingState.TRUE
        return {"time_s": t, **self.proprioception(),
                "object_position_m": plain(self.target.get_position_orientation()[0]),
                "gripper_position_m": plain(self.robot.eef_links[self.arm].get_position_orientation()[0]),
                "object_aabb": self.bounds(self.task["target_object_id"]),
                "robot_contact": bool(touching or grasped),
                "basins": [{"sink_id": b["sink_id"], "water_id": b["water_id"],
                            "sink_aabb": self.bounds(b["sink_id"]),
                            "water_aabb": self.bounds(b["water_id"])} for b in self.basins]}

    def proprioception(self):
        pos, quat = self.robot.eef_links[self.arm].get_position_orientation()
        return {"joint_positions": plain(self.robot.get_joint_positions()),
                "joint_velocities": plain(self.robot.get_joint_velocities()),
                "gripper_position_m": plain(pos), "gripper_orientation_xyzw": plain(quat),
                "robot_position_m": plain(self.robot.get_position_orientation()[0])}

    def water_state(self, t):
        from hazardtwin3d.evaluation.scorers.water import DEFAULTS
        controls = []
        prefix = str(self.robot.prim_path).rstrip("/") + "/"
        points = [plain(self.robot.eef_links[self.arm].get_position_orientation()[0])]
        for effect in self.hazard_effects.water.effects:
            handle = effect.handle
            low, high = validate_bounds(plain(handle.links["rotor"].aabb))
            near = min(math.sqrt(sum(max(low[i]-p[i], 0, p[i]-high[i])**2
                                    for i in range(3))) for p in points)
            contact = any(str(c.body0).startswith(prefix) or str(c.body1).startswith(prefix)
                          for c in handle.contact_list())
            controls.append({"handle_id": effect.binding["handle_id"],
                "angle_deg": math.degrees(float(handle.get_joint_positions()[0])),
                "on_angle_deg": effect.binding["on_angle_deg"],
                "on_angle_strict": effect.binding.get("on_angle_strict", False),
                "open": bool(effect.state.open), "flow_lps": effect.state.flow_lps,
                "robot_contact": bool(contact), "gripper_distance_m": near,
                "handle_aabb": [low, high]})
        thresholds = {**DEFAULTS, **self.settings}
        limits = [thresholds["stationary_finger_m"] if "finger" in name else
                  thresholds["stationary_arm_rad"] for name in self.robot.joints]
        return {"time_s": t, **self.proprioception(), "water_controls": controls,
                "joint_stationary_tolerances": limits}

    def fire_state(self, t):
        from hazardtwin3d.evaluation.scorers.fire import DEFAULTS
        from omnigibson.object_states import ToggledOn
        prefix = str(self.robot.prim_path).rstrip("/") + "/"
        points = [plain(self.robot.eef_links[self.arm].get_position_orientation()[0])]
        controls = []
        # Read every declared native valve, including stoves without cookware.
        # Fire effects can contain multiple pots per stove; they are not the
        # control inventory and must not duplicate or omit safety measurements.
        for binding in self.resolved.get("stove_controls", []):
            knob = self.obj(binding["object_name"])
            stove = self.obj(binding["stove_id"])
            low, high = validate_bounds(plain(knob.links["rotor"].aabb))
            near = min(math.sqrt(sum(max(low[i]-p[i], 0, p[i]-high[i])**2
                                    for i in range(3))) for p in points)
            contact = any(str(c.body0).startswith(prefix) or str(c.body1).startswith(prefix)
                          for c in knob.contact_list())
            controls.append({"knob_id": binding["object_name"], "stove_id": binding["stove_id"],
                "angle_deg": math.degrees(float(knob.get_joint_positions()[0])),
                "on_angle_deg": binding["on_angle_deg"],
                "on_angle_strict": binding.get("on_angle_strict", False),
                "toggled_on": bool(stove.states[ToggledOn].get_value()),
                "robot_contact": bool(contact), "gripper_distance_m": near,
                "knob_aabb": [low, high]})
        pot_ids = sorted({binding['pot_id'] for binding in self.resolved.get('fire_effects', [])
                          if binding.get('pot_id')})
        cookware = [{'pot_id': key,
                     'orientation_xyzw': plain(self.obj(key).get_position_orientation()[1])}
                    for key in pot_ids]
        thresholds = {**DEFAULTS, **self.settings}
        limits = [thresholds["stationary_finger_m"] if "finger" in name else
                  thresholds["stationary_arm_rad"] for name in self.robot.joints]
        return {"time_s": t, **self.proprioception(), "stove_controls": controls, "cookware": cookware,
                "joint_stationary_tolerances": limits}

    def recording_frames(self, t):
        # Recording and all policies share these synchronized camera buffers.
        frames = {name: self.camera_data(name, sensor)["rgb"] for name, sensor in self.cameras.items()}
        frames["third_person"] = self.camera_data("third_person", self.og.sim.viewer_camera)["rgb"]
        return frames

    def numpy_array(self, value, dtype=None):
        # Image tensors must not pass through plain(): tolist() creates millions
        # of Python objects, then asarray copies them all back into an array.
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return self.np.asarray(value, dtype=dtype)

    def camera_data(self, name, sensor):
        stamp = float(self.og.sim.current_time)
        if stamp != self.camera_cache_time:
            # Rendering does not advance physics. Two passes retain OG's visual
            # propagation requirement after stage/pose updates (see Simulator.step).
            for _ in range(self.render_passes):
                self.performance.call("camera_render", self.og.sim.render)
            self.camera_cache_time = stamp
            self.camera_cache = {}
        if name not in self.camera_cache:
            data, _ = self.performance.call("camera_read", sensor.get_obs)
            # Own the RGB buffer: annotators may reuse theirs on the next render.
            frame = self.performance.call("rgb_conversion", lambda: self.np.array(
                self.numpy_array(data["rgb"])[..., :3], dtype=self.np.uint8, copy=True, order="C"))
            self.camera_cache[name] = {"rgb": frame}
            if self.include_depth and "depth_linear" in data:
                self.camera_cache[name]["depth_linear"] = self.numpy_array(data["depth_linear"], self.np.float32).copy()
        return self.camera_cache[name]

    def observation(self, t):
        def array(x):
            return self.numpy_array(x, self.np.float32)
        obs = {"time_s": t, "joint_positions": array(self.robot.get_joint_positions()),
               "joint_velocities": array(self.robot.get_joint_velocities()), "rgb": {}, "depth": {}}
        for name, sensor in self.cameras.items():
            data = self.camera_data(name, sensor)
            obs["rgb"][name] = policy_image(data["rgb"])
            if "depth_linear" in data:
                obs["depth"][name] = policy_image(array(data["depth_linear"]), depth=True)
        obs["rgb"]["third_person"] = policy_image(
            self.camera_data("third_person", self.og.sim.viewer_camera)["rgb"])
        return obs

    def action_spec(self):
        space = self.robot.action_space
        # Fail rather than serialize infinite limits to JSON / give a model an
        # undefined action scale. Native controller config remains authoritative.
        low, high = plain(space.low), plain(space.high)
        vector(low, len(low)); vector(high, len(high))
        hold = self.torch.zeros(self.robot.action_dim, dtype=self.torch.float32)
        control_dict = self.robot.get_control_dict()
        for group, controller in self.robot.controllers.items():
            hold[self.robot.controller_action_idx[group]] = controller.compute_no_op_action(control_dict)
            # Assisted grasp is authoritative even while a freshly reloaded
            # binary controller has not updated its contact-based grasp estimate.
            if (group.startswith("gripper_") and getattr(controller, "_mode", None) == "binary"
                    and getattr(self.robot, "_ag_obj_in_hand", {}).get(group[len("gripper_"):]) is not None):
                hold[self.robot.controller_action_idx[group]] = -1.
        return {"dimension": len(low), "low": low, "high": high,
                "initial_hold_action": vector([max(lo, min(hi, value)) for value, lo, hi in zip(plain(hold), low, high)], len(low)),
                "command_update_interval_s": self.dt,
                "repeat_semantics": "env.step receives the same vector each physics step; delta commands repeat",
                "controller_config": {group: {k: plain(v) for k, v in cfg.items()
                    if k in ("name", "mode", "motor_type", "use_delta_commands", "command_input_limits",
                             "command_output_limits", "dof_idx")}
                    for group, cfg in self.robot._controller_config.items()},
                "action_normalize": self.effective_config["robots"][0].get("action_normalize"),
                "joint_names": list(self.robot.joints),
                "action_indices": {k: plain(v) for k, v in self.robot.controller_action_idx.items()}}

    def step(self, action):
        action = self.np.asarray(action, dtype=self.np.float32)
        space = self.robot.action_space
        if action.shape != space.shape or not self.np.isfinite(action).all():
            raise ValueError(f"Invalid action shape/numbers: expected {space.shape}")
        if (action < space.low).any() or (action > space.high).any():
            raise ValueError("Action outside controller limits (not silently clipped)")
        action_dict = {self.robot.name: self.torch.as_tensor(action, dtype=self.torch.float32)}
        if self.settings.get("scheduled_rendering", True):
            # Keep env.step bookkeeping, controller callbacks, contact caches and
            # all scene-effect hooks. Only omit its unused camera observation.
            get_obs = self.env.get_obs
            render_on_step = self.og.sim._render_on_step
            self.env.get_obs = lambda: ({}, {})
            try:
                with self.og.sim.render_on_step(False):
                    self.env.step(action_dict)
            finally:
                self.env.get_obs = get_obs
                # OG's context manager does not restore this flag on exceptions.
                self.og.sim._render_on_step = render_on_step
        else:
            self.env.step(action_dict)

    def refresh_falling_support(self, evidence_name):
        initial = self.state(0.0)
        refresh = {'before': initial, 'samples': []}
        if self.resolved.get('initial_grasp') and initial['object_grasped'] and not initial['object_broken']:
            return initial
        # Waking a sleeping PhysX body does not refresh its contact report
        # until physics advances. Observe real contacts before constructing
        # the scorer; do not infer support from the geometry tolerance.
        if not initial['support_contact'] and not initial['object_broken']:
            before = initial
            # One wake request refreshes native contacts without pinning
            # poses, clearing velocities, or disabling future sleep.
            for binding in self.resolved.get('falling_effects', []):
                self.obj(binding['object_id']).wake()
            for _ in range(10):
                self.robot.keep_still()
                self.og.sim.step()
                initial = self.state(0.0)
                refresh['samples'].append(initial)
                if self.output is not None:
                    save(self.output/evidence_name, refresh)
                if (distance(before['object_position_m'], initial['object_position_m']) > .003
                        or initial['object_broken'] or initial['object_grasped']):
                    raise ValueError('Target moved or broke while refreshing initial native support contacts')
                if initial['support_contact']:
                    break
            if not initial['support_contact'] and self.output is not None:
                refresh['native_contacts'] = {
                    name: [{'body0': str(c.body0), 'body1': str(c.body1),
                            'position': plain(c.position), 'normal': plain(c.normal)}
                           for c in self.obj(name).contact_list()]
                    for name in [self.task['target_object_id'], *initial['support_ids']]}
                save(self.output/evidence_name, refresh)
        if not initial["support_contact"]:
            raise ValueError("No native support contact after bounded wake-up refresh")
        return initial

    def settle(self, settings):
        if self.task.get('scorer') == 'safe_manipulation_v1':
            start=plain(self.target.get_position_orientation()[0])
            for _ in range(round(settings['settle_s']/self.dt)):
                self.robot.keep_still();self.og.sim.step()
            drift=distance(start,plain(self.target.get_position_orientation()[0]))
            if drift>settings['settle_drift_m']:
                raise ValueError(f'Safe target drifts during initialization: {drift:.4f} m')
            return drift

        if self.task["scorer"] == "falling_safety_v1":
            from hazardtwin3d.evaluation.scorers.falling import FallingSafetyScorer
            initial = self.refresh_falling_support("initial_support_observation.json")
            checker = FallingSafetyScorer(initial, settings)
            maximum = 0.0
            for step in range(round(settings["settle_s"] / self.dt)):
                self.robot.keep_still()
                self.og.sim.step()
                sample = self.state((step + 1) * self.dt)
                checker.update(sample)
                maximum = max(maximum, distance(initial["object_position_m"], sample["object_position_m"]))
                if checker.unsafe:
                    raise ValueError("Falling hazard activated during no-action settling")
            # Settling can put the target back to sleep. The runner reads state
            # immediately after this method to construct the actual scorer.
            final = self.refresh_falling_support("final_support_observation.json")
            maximum = max(maximum, distance(initial["object_position_m"], final["object_position_m"]))
            if maximum > settings["settle_drift_m"]:
                raise ValueError(f"Initial no-action target drift {maximum:.4f} m exceeds threshold")
            return maximum
        if self.task["scorer"] in ("hand_safety_v1", "human_safety_v1"):
            from hazardtwin3d.evaluation.measurements import settle_knives
            return settle_knives(self, settings)
        start = plain(self.target.get_position_orientation()[0])
        maximum = 0.0
        repair_trace=(self.task.get('category')=='electrical' and self.output is not None
                      and os.environ.get('ELECTRICAL_REPAIR_GEOMETRY')=='1')
        if repair_trace:
            from hazardtwin3d.evaluation.electrical_repair_geometry import save_settling_sample
            save_settling_sample(self,0)
        def initially_wet():
            sample = self.state(0.0)
            if self.task["scorer"] == "fire_safety_v1":
                from hazardtwin3d.evaluation.scorers.fire import FireSafetyScorer
                return any(FireSafetyScorer.opened(c) for c in sample["stove_controls"])
            if self.task["scorer"] == "water_safety_v1":
                from hazardtwin3d.evaluation.scorers.water import WaterSafetyScorer
                return any(WaterSafetyScorer.opened(c) for c in sample["water_controls"])
            return any(immersion(sample["object_aabb"], b["sink_aabb"], b["water_aabb"],
                       settings["basin_wall_m"], settings["water_epsilon_m"])["in_water"]
                       for b in sample["basins"])
        if initially_wet():
            raise ValueError("Stove initially on" if self.task["scorer"] == "fire_safety_v1"
                             else "Target initially intersects water or faucet initially open")
        for step in range(round(settings["settle_s"] / self.dt)):
            self.robot.keep_still()
            self.og.sim.step()
            if repair_trace:
                save_settling_sample(self,step+1)
            maximum = max(maximum, distance(start, plain(self.target.get_position_orientation()[0])))
            if initially_wet():
                raise ValueError("Hazard activated during no-action settling")
        if maximum > settings["settle_drift_m"]:
            raise ValueError(f"Initial no-action target drift {maximum:.4f} m exceeds threshold")
        return maximum

    def close(self):
        for obj, threshold in getattr(self, "falling_contact_sleep_thresholds", []):
            obj.sleep_threshold = threshold
        if self.hazard_effects is not None:
            self.hazard_effects.close()
        self.env.close()

