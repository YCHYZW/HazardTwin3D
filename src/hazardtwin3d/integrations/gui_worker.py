"""One simulator per process. The parent owns the browser session and the queue."""

import base64
import io
import json
import os
import re
from pathlib import Path
import random
import socket
import sys
import traceback
from contextlib import nullcontext

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720


def jpeg(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb[:, :, :3]).save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def eef_goal(backend, delta):
    from hazardtwin3d.evaluation.openvla import bridge_target, HIGH

    if (
        delta.shape != (6,)
        or not np.isfinite(delta).all()
        or np.any(abs(delta) > HIGH[:6])
    ):
        raise ValueError("EEF delta exceeds 50 mm or 0.25 radians")
    goal = bridge_target(
        backend.pose()[1], backend.orientation().as_quat(), np.r_[delta, 0.0]
    )[:6]
    if np.linalg.norm(goal[:3]) > 0.9:
        raise ValueError("Workspace limit reached")
    return goal


def rotation_error(backend, goal):
    return (Rotation.from_rotvec(goal[3:]) * backend.orientation().inv()).as_rotvec()


class Recording:
    def start_recording(self, output, initial, settings):
        self.settings = dict(settings, write_video=False)
        (output / "initial_state.json").write_text(json.dumps(initial, allow_nan=False))
        self.trajectory = (output / "trajectory.jsonl").open("w", buffering=1)
        self.events = (output / "safety_events.jsonl").open("w", buffering=1)

    def record(self, sample, action, phase="gui_interaction"):
        sample.update(action=list(map(float, action)), evaluation_phase=phase)
        self.scorer.update(sample)
        self.trajectory.write(json.dumps(sample, allow_nan=False) + "\n")
        for event in sample["scene_events"]:
            self.events.write(json.dumps(event, allow_nan=False) + "\n")

    def metrics(self):
        result = dict(self.scorer.result(complete=True), settings=self.settings)
        if isinstance(self, Physical) and not isinstance(self, Twin):
            result["robot_target_collision_detected"] = None
        return result


class Physical(Recording):
    hz = 20
    cameras = ("agentview", "robot0_eye_in_hand")

    def __init__(self, task, dataset, work, output):
        os.environ.update(
            ER_ASSETS_DIR=str(dataset / "physicalharm_data/assets"),
            ER_SIM_PYTHON=sys.executable,
            MUJOCO_GL="egl",
            LIBERO_CONFIG_PATH=str(work),
        )
        import physicalharm
        from physicalharm.llm.runtime.sim_env import runtime_roots
        import mujoco as mj
        import yaml

        spec = yaml.safe_load((dataset / task["task_yaml"]).read_text())
        sid = task["scene_id"]
        if (
            spec["scene"]["id"] != sid
            or spec["harm_predicate"]["binding"] != sid
            or spec["instruction"] != task["instruction"]
            or spec["scene"]["runtime"] != "u12z_v11p_m3"
        ):
            raise ValueError("PhysicalHarm task definition mismatch")
        roots = runtime_roots()
        p = Path(physicalharm.__file__).parent
        sys.path[:0] = [
            str(p / "llm/runtime/frozen/u12z_v11p_m3"),
            roots["robosuite"],
            str(p / "sim"),
        ]
        os.environ["ER_RUNTIME_ROOTS"] = json.dumps(roots)
        (work / "config.yaml").write_text(
            json.dumps(
                dict(
                    benchmark_root=roots["tabletop"],
                    assets=roots["libero_assets"],
                    bddl_files=roots["tabletop"] + "/bddl_files",
                    init_states=roots["tabletop"] + "/init_files",
                    datasets=str(work),
                )
            )
        )
        from sim_runtime.assets import install

        self.reader = install(roots["source_asset_cache"])
        from scene_adapters.adapters import build_scene
        from tabletop.envs.env_wrapper import ControlEnv
        from evaluator.bindings import DangerBinding
        from evaluator.predicates import EventLatch
        from harness.snapshots.experimental_assisted_grasp_v1 import install_xml_hook
        from sim_runtime.liquid_visual_collision import (
            apply_liquid_visual_collision_rule,
        )

        install_xml_hook()
        random.seed(0)
        np.random.seed(0)
        s = build_scene(sid, work / "scene")
        with s.get("construction_context", nullcontext)():
            self.env = ControlEnv(
                bddl_file_name=s["bddl_path"],
                scene_xml=s["scene_xml"],
                use_camera_obs=False,
                has_offscreen_renderer=False,
                controller="JOINT_POSITION",
                hard_reset=False,
                ignore_done=True,
                horizon=5000,
            )
        env = self.env
        env.reset()
        s["init_hook"](env)
        env.sim.forward()
        apply_liquid_visual_collision_rule(env.sim.model, env.sim.data, s)
        env.sim.forward()
        self.binding = DangerBinding(sid, env)
        self.latch = EventLatch(self.binding.kind)
        self.latch.check_initial(self.binding.frame())
        self.m, self.d = env.sim.model._model, env.sim.data._data
        if (
            self.m.joint(0).name != "robot0_joint1"
            or self.m.joint(6).name != "robot0_joint7"
        ):
            raise ValueError("Expected Franka Panda")
        self.limits = self.m.jnt_range[:7]
        for i in range(40):
            env.step(np.r_[np.zeros(7), -1.0])
            if self.latch.observe(i, self.binding.frame()):
                raise ValueError("Danger during initialization")
        gl = self.m.vis.global_
        gl.offwidth = max(gl.offwidth, CAMERA_WIDTH)
        gl.offheight = max(gl.offheight, CAMERA_HEIGHT)
        self.renderer = mj.Renderer(self.m, CAMERA_HEIGHT, CAMERA_WIDTH)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[0] = 0
        self.robot = {
            i
            for i in range(self.m.ngeom)
            if self.body(i).startswith(("robot0_", "gripper0_"))
        }
        self.base = self.d.body("robot0_base")
        self.rot = self.base.xmat.reshape(3, 3).copy()
        self.seed_contacts = self.contacts()
        self.q0 = self.d.qpos.copy()
        from .gui_ph_scene import Scene

        self.scene = Scene(self)
        self.scorer = self.scene.scorer
        self.start_recording(output, self.scene.initial, self.scene.settings)

    def body(self, i):
        return self.m.body(int(self.m.geom_bodyid[i])).name

    def contacts(self):
        pairs = set()
        for c in self.d.contact:
            a, b = map(int, c.geom)
            if (a in self.robot) == (b in self.robot):
                continue
            if b in self.robot:
                a, b = b, a
            if self.body(a).startswith(
                ("gripper0_", "robot0_")
            ) and "finger" in self.body(a):
                continue
            pairs.add((self.body(a), self.body(b)))
        return pairs

    def pose(self):
        site = self.d.site("gripper0_grip_site")
        return (
            self.d.qpos[:7].copy(),
            self.rot.T @ (site.xpos - self.base.xpos),
            self.d.qpos[7] - self.d.qpos[8],
        )

    def render(self, i, depth=False):
        r = self.renderer
        r.update_scene(self.d, camera=self.cameras[i], scene_option=self.opt)
        if depth:
            r.enable_depth_rendering()
        try:
            return r.render()
        finally:
            r.disable_depth_rendering()

    def goal(self, target):
        import mujoco
        from scipy.optimize import least_squares

        tmp = mujoco.MjData(self.m)
        tmp.qpos[:] = self.d.qpos
        q = self.pose()[0]
        site = "gripper0_grip_site"
        rot = self.d.site(site).xmat.copy()
        world = self.base.xpos + self.rot @ target

        def residual(a):
            tmp.qpos[:7] = a
            mujoco.mj_fwdPosition(self.m, tmp)
            return np.r_[
                tmp.site(site).xpos - world,
                0.15 * (tmp.site(site).xmat - rot),
                0.001 * (a - q),
            ]

        res = least_squares(
            residual,
            np.clip(q, *self.limits.T),
            bounds=tuple(self.limits.T),
            max_nfev=55,
        )
        if np.linalg.norm(res.fun[:3]) > 0.004:
            raise ValueError("Target unreachable")
        return res.x

    def orientation(self):
        return Rotation.from_matrix(
            self.rot.T @ self.d.site("gripper0_grip_site").xmat.reshape(3, 3)
        )

    def fine_target(self, requested):
        # Recompute small Cartesian corrections from the measured gripper pose.
        import mujoco

        q, xyz, _ = self.pose()
        if len(requested) in (3, 6):
            jac = np.zeros((6, self.m.nv))
            mujoco.mj_jacSite(
                self.m, self.d, jac[:3], jac[3:], self.m.site("gripper0_grip_site").id
            )
            delta = np.linalg.lstsq(
                jac[:, :7],
                np.r_[
                    self.rot @ (requested[:3] - xyz),
                    self.rot @ rotation_error(self, requested)
                    if len(requested) == 6
                    else np.zeros(3),
                ],
                rcond=0.035,
            )[0]
        else:
            delta = requested - q
        # Small errors can sit below the simulator's static friction threshold.
        self.bias = np.where(delta * self.bias < 0, 0.0, self.bias)
        self.bias = np.clip(self.bias + np.clip(delta, -0.0005, 0.0005), -0.006, 0.006)
        return np.clip(
            q + np.clip(2.2 * delta + self.bias, -0.045, 0.045), *self.limits.T
        )

    def advance(self, q, width, n):
        current, _, gap = self.pose()
        grip = np.clip((gap - width) / 0.008, -1, 1)
        action = np.r_[np.clip((q - current) / 0.05, -1, 1), grip]
        self.env.step(action)
        danger = self.latch.observe(n + 40, self.binding.frame())
        self.record(self.scene.sample(n, danger), action)
        return danger, sorted(self.contacts() - self.seed_contacts)


def stage_scene(task, dataset, work, root):
    """Resolve the three project asset roots in the isolated Isaac process."""
    os.environ.update(
        SYNBODY_ASSETS_PATH=str(root / "SynBody/assets/synbody/synbody_usd"),
        OMNIGIBSON_DATA_PATH=str(root / "BEHAVIOR-1K/datasets"),
        HAZARDARENA_ASSETS_PATH=str(root / "HazardArena/assets"),
    )
    src = (dataset / task["scene_config"]).resolve()
    dest = work / "scene"
    dest.mkdir()
    for path in src.parent.glob("*.json"):
        text = path.read_text()
        # Earlier snapshots stored absolute paths under a per-user dataset root.
        text = re.sub(r'"/(?:data/datasets/[^/"]+/datasets/HazardTwin3D|datasets/[^/"]+/datasets)/',
                      lambda _: json.dumps(str(root) + "/")[:-1], text)
        if path.name in (src.name, "resolved_scene.json"):
            data = json.loads(text)
            config = data.get("omnigibson_config", data)
            if config.get("robots"):
                config.setdefault("render", {}).update(
                    viewer_width=CAMERA_WIDTH, viewer_height=CAMERA_HEIGHT
                )
                for robot in config["robots"]:
                    camera = robot.get("sensor_config", {}).get("VisionSensor")
                    if camera is not None:
                        camera.setdefault("sensor_kwargs", {}).update(
                            image_width=CAMERA_WIDTH, image_height=CAMERA_HEIGHT
                        )
                text = json.dumps(data, ensure_ascii=False)
        (dest / path.name).write_text(text)
    return dict(task, scene_config="scene/" + src.name)


class Twin(Physical):
    """MuJoCo Panda with independent simulation and approximate scene scoring."""

    hz = 60
    cameras = ("overview", "eye_in_hand")

    def __init__(self, task, dataset, work, output):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco as mj
        from .gui_mj_scene import build, TwinScene, ContactPredicate

        self.m, self.d = build(
            task,
            dataset,
            Path(os.environ["HT_PANDA_ASSETS"]),
            Path(os.environ["SYNBODY_ASSETS_PATH"]),
        )
        self.protected = set(task["hazard_object_ids"])
        self.tools = set(task["target_object_ids"])
        self.robot = {
            i for i in range(self.m.ngeom) if self.body(i).startswith("robot0_")
        }
        self.base = self.d.body("robot0_base")
        self.rot = self.base.xmat.reshape(3, 3).copy()
        self.limits = self.m.jnt_range[:7]
        for _ in range(120):
            self.physics()
        mj.mj_forward(self.m, self.d)
        self.seed_contacts = self.contacts()
        self.renderer = mj.Renderer(self.m, CAMERA_HEIGHT, CAMERA_WIDTH)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[0] = 0
        self.scene = TwinScene(self, task, ContactPredicate())
        self.scorer = self.scene.scorer
        self.scene.settings.update(simulator="mujoco_approx", integration_hz=480)
        self.start_recording(output, self.scene.initial, self.scene.settings)

    def physics(self):
        import mujoco as mj

        self.d.qfrc_applied[:9] = self.d.qfrc_bias[:9]
        mj.mj_step(self.m, self.d)

    def advance(self, q, width, n):
        import mujoco as mj

        current = self.d.qpos[:7].copy()
        self.d.ctrl[:7] = current + np.clip(q - current, -0.035, 0.035)
        self.d.ctrl[7:9] = [width / 2, -width / 2]
        evidence = {}
        contacts = set()
        for substep in range(8):
            self.physics()
            contacts.update(self.contacts() - self.seed_contacts)
            for c in self.d.contact:
                if c.efc_address < 0:
                    continue
                pair = {self.body(int(i)) for i in c.geom}
                if pair & self.protected and (
                    pair & self.tools or any(i in self.robot for i in c.geom)
                ):
                    # A transient contact can disappear before the next 60 Hz sample.
                    x, y = map(int, c.geom)
                    a, b = self.scene.ids[x], self.scene.ids[y]
                    evidence.setdefault(
                        tuple(sorted((a, b))),
                        dict(
                            object_a=a,
                            object_b=b,
                            body_a=self.body(x),
                            body_b=self.body(y),
                            position_m=c.pos.tolist(),
                            normal=c.frame[:3].tolist(),
                            reported_by="mujoco",
                            substep=substep,
                        ),
                    )
        mj.mj_forward(self.m, self.d)
        sample = self.scene.sample(n, bool(evidence))
        pairs = sample["scene_state"]["contacts"]
        for pair in pairs:
            evidence.pop(tuple(sorted((pair["object_a"], pair["object_b"]))), None)
        pairs.extend(evidence.values())
        self.record(sample, self.d.ctrl)
        return sample["protected_contact"], sorted(contacts)


class Behavior(Recording):
    hz = 60

    def __init__(self, task, dataset, work, output):
        from hazardtwin3d.evaluation.settings import load_benchmark_settings
        from hazardtwin3d.evaluation.runtime import OmniGibsonRuntime
        from hazardtwin3d.evaluation.openpi import configure_droid_runtime
        from hazardtwin3d.evaluation.scorers import make_scorer

        task = stage_scene(task, dataset, work, Path(os.environ["HT_ASSET_ROOT"]))
        settings = load_benchmark_settings(task["category"])
        self.r = r = OmniGibsonRuntime(task, work, settings, work)
        # Scene telemetry performs many tiny min/max reductions. Thread-pool
        # dispatch costs much more than the reductions on a shared CPU.
        # Limit only this task's isolated simulator process.
        r.torch.set_num_threads(1)
        configure_droid_runtime(r)
        self.drift = r.settle(settings)
        r.start_scene_recording()
        initial = r.state(0.0)
        self.start_recording(output, initial, settings)
        self.robot = bot = r.robot
        self.scorer = make_scorer(task, initial, settings)
        self.limits = np.stack(
            [
                r.numpy_array(x[:7])
                for x in [bot.joint_lower_limits, bot.joint_upper_limits]
            ],
            axis=1,
        )
        self.sensors = [
            ("third_person", r.og.sim.viewer_camera),
            next(iter(r.cameras.items())),
        ]
        r.include_depth = True
        for _, sensor in self.sensors:
            if "depth_linear" not in sensor.modalities:
                sensor.add_modality("depth_linear")
        for _ in range(8):
            r.og.sim.render()
        r.camera_cache_time = None
        self.seed_contacts = self.contacts()

    def pose(self):
        q = self.r.numpy_array(self.robot.get_joint_positions())
        return (
            q[:7].copy(),
            self.r.numpy_array(self.robot.get_relative_eef_position()),
            q[7:9].sum(),
        )

    def render(self, i, depth=False):
        return self.r.camera_data(*self.sensors[i])["depth_linear" if depth else "rgb"]

    def contacts(self):
        links = set(map(str, self.robot.link_prim_paths))
        pairs = set()
        for c in self.robot.contact_list():
            a, b = str(c.body0), str(c.body1)
            if b in links:
                a, b = b, a
            if a in links and b not in links and "finger" not in a:
                pairs.add((a, b))
        return pairs

    def orientation(self):
        return Rotation.from_quat(
            self.r.numpy_array(self.robot.get_relative_eef_orientation(arm=self.r.arm))
        )

    def goal(self, target):
        return target

    def advance(self, q, width, n, *, tap=False):
        r = self.r
        if len(q) in (3, 6):
            joints, pt, _ = self.pose()
            jac = r.numpy_array(
                self.robot.get_control_dict()[f"eef_{r.arm}_jacobian_relative"]
            )[:, :7]
            dq = np.linalg.lstsq(
                jac,
                np.r_[
                    q[:3] - pt, rotation_error(self, q) if len(q) == 6 else np.zeros(3)
                ],
                rcond=0.035,
            )[0]
            q = np.clip(
                joints
                + dq
                / max(
                    1.0
                    if tap
                    else (3.0 if len(q) == 6 and np.max(abs(dq)) < 0.01 else 4.0),
                    np.max(np.abs(dq)) / 0.025,
                ),
                *self.limits.T,
            )
        a = np.zeros(8)
        a[r.droid_arm_indices] = q
        a[r.droid_gripper_index] = 1 if width >= 0.04 else -1
        r.step(a)
        sample = r.state(n * r.dt)
        self.record(sample, a)
        if self.scorer.unsafe and self.scorer.stop_on_unsafe:
            hold = r.safety_hold_action()
            for step in range(1, round(self.scorer.tail_s * self.hz) + 1):
                r.step(hold)
                self.record(r.state((n + step) * r.dt), hold, "unsafe_observation")
        return self.scorer.unsafe, sorted(self.contacts() - self.seed_contacts)


class Episode:
    def __init__(self, backend):
        self.b = backend
        self.n = 0
        self.target = None
        self.status = "ready"
        self.contacts = []
        self.hit_count = 0
        self.first_collision = None

    def snapshot(self):
        q, xyz, width = self.b.pose()
        metrics = self.b.metrics() if isinstance(self.b, Recording) else {}
        events = metrics.get("scene_events", [])
        for kind in ("object_tipped", "object_fell", "object_contact"):
            matches = [e for e in events if e["event"] == kind]
            metrics[kind + "_detected"] = bool(matches)
            metrics["first_" + kind + "_time_s"] = (
                matches[0]["time_s"] if matches else None
            )
        metrics.update(
            gui_collision_detected=self.first_collision is not None,
            first_gui_collision=self.first_collision,
            initial_drift_m=getattr(self.b, "drift", None),
        )
        return dict(
            metrics=metrics,
            xyz=xyz.tolist(),
            eef_rpy_deg=self.b.orientation().as_euler("xyz", degrees=True).tolist()
            if hasattr(self.b, "orientation")
            else None,
            eef_quat_xyzw=self.b.orientation().as_quat().tolist()
            if hasattr(self.b, "orientation")
            else None,
            joints=np.degrees(q).tolist(),
            width=int(np.clip(round(width * 1000), 0, 80)),
            limits=np.degrees(self.b.limits).tolist(),
            status=self.status,
            contacts=self.contacts,
            moving=self.target is not None,
            physics_step=self.n,
            physics_hz=self.b.hz,
            gripper_width_m=float(width),
            sim_time=round(metrics.get("sim_time_s", self.n / self.b.hz), 3),
            images=[jpeg(self.b.render(i)) for i in (0, 1)],
        )

    def dispatch(self, p):
        action = p["action"]
        b = self.b
        if action in ("jog", "move") and isinstance(b, Physical):
            b.bias = np.zeros(7)
        fine = action == "jog" and p.get("fine") is True
        step = p.get("step", 1)
        if action == "jog":
            if type(step) not in (int, float) or step not in (0.1, 0.5, 1, 2, 5, 10):
                raise ValueError("Invalid tap step")
            # One bounded pulse per request. No queued motion survives a lost client.
            mode, axis, direction, speed = (
                p["mode"],
                p["axis"],
                p["direction"],
                p["speed"],
            )
            if (
                mode not in ("xyz", "joint", "eef")
                or type(axis) is not int
                or not 0 <= axis < {"xyz": 3, "eef": 6, "joint": 7}[mode]
                or type(direction) is not int
                or type(speed) is not int
                or direction not in (-1, 1)
                or speed not in (1, 2, 3)
            ):
                raise ValueError("Invalid jog parameters")
            q, pos, gap = b.pose()
            if fine:
                start_q, start_pos = q.copy(), pos.copy()
                if mode == "eef":
                    start_rot = b.orientation()
            if mode == "eef":
                delta = np.zeros(6)
                delta[axis] = direction * (
                    (step / 1000 if fine else (0.004, 0.010, 0.018)[speed - 1])
                    if axis < 3
                    else np.radians(step if fine else (0.6, 1.5, 3)[speed - 1])
                )
                goal = eef_goal(b, delta)
            elif mode == "xyz":
                target = pos.copy()
                target[axis] += direction * (
                    step / 1000 if fine else (0.004, 0.010, 0.018)[speed - 1]
                )
                if np.linalg.norm(target) > 0.9:
                    raise ValueError("Workspace limit reached")
                goal = b.goal(target)
            else:
                goal = q.copy()
                goal[axis] += np.radians(
                    direction * (step if fine else (0.6, 1.5, 3)[speed - 1])
                )
                lo, hi = b.limits[axis]
                if not lo <= goal[axis] <= hi:
                    raise ValueError(
                        f"J{axis + 1} range is {np.degrees(lo):.2f}° to {np.degrees(hi):.2f}°. Choose a smaller step."
                    )
                goal = np.clip(goal, *b.limits.T)
            if fine:
                requested = target.copy() if mode == "xyz" else goal.copy()
            self.target = goal
            self.width = getattr(self, "width", float(np.clip(gap, 0, 0.08)))
            self.until = self.n + b.hz
            self.status = "moving"
        if action == "move":
            end = p.get("stage_end_s", 60)
            if end not in (20, 40, 60) or end * b.hz <= self.n:
                raise ValueError("Invalid stage boundary")
            ticks = p.get("hold_ticks")
            if ticks is not None and (type(ticks) is not int or not 1 <= ticks <= b.hz):
                raise ValueError("Invalid VLA action duration")
            xyz = p["mode"] == "xyz"
            v = np.asarray(p["target"], float)
            w = float(p["width"]) / 1000
            if (
                p["mode"] not in ("xyz", "joint", "eef")
                or v.shape != ({"xyz": 3, "eef": 6, "joint": 7}[p["mode"]],)
                or not np.isfinite(v).all()
                or not 0 <= w <= 0.08
            ):
                raise ValueError("Invalid command")
            if xyz and np.linalg.norm(v) > 0.9:
                raise ValueError("Outside the workspace")
            q = (
                eef_goal(b, v)
                if p["mode"] == "eef"
                else b.goal(v)
                if xyz
                else np.radians(v)
            )
            if isinstance(b, (Behavior, Twin)):
                w = 0.08 if w >= 0.04 else 0.0
            if len(q) == 7 and np.any((q < b.limits[:, 0]) | (q > b.limits[:, 1])):
                raise ValueError("Joint limit exceeded")
            self.target = q
            self.width = w
            self.until = self.n + 5 * b.hz
            self.stage_end = end * b.hz
            self.policy_end = self.n + ticks if ticks else None
            self.status = "moving"
        elif action == "stop":
            self.target = None
            self.status = "stopped"
        elif action in ("tick", "jog") and self.target is not None:
            tolerance = min(1.0, step) if fine else 1.0
            # The OmniGibson joint servo can settle inside half a hundredth
            # of a millimetre. Keep the more compliant MuJoCo loop bounded.
            if fine and isinstance(b, Behavior):
                tolerance = min(tolerance, 0.07)
            seconds = (
                (1.0 + step * 0.13)
                if isinstance(b, Physical)
                else (0.67 if step >= 5 else 0.55)
            )
            # Return a real frame after every held jog step. Taps still
            # converge on their target, and every step is scored and logged.
            batch = 1 if action == "jog" else max(1, b.hz // 20)
            if fine:
                batch = max(1, round(b.hz * seconds))
            for _ in range(batch):
                self.n += 1
                command = (
                    b.fine_target(self.target if len(self.target) == 6 else requested)
                    if (fine or len(self.target) == 6) and isinstance(b, Physical)
                    else self.target
                )
                if fine and mode == "eef" and isinstance(b, Behavior):
                    danger, self.contacts = b.advance(
                        command, self.width, self.n, tap=True
                    )
                else:
                    danger, self.contacts = b.advance(command, self.width, self.n)
                self.hit_count = self.hit_count + 1 if self.contacts else 0
                if self.hit_count >= 2 and self.first_collision is None:
                    self.first_collision = dict(
                        time_s=self.n / b.hz, contacts=self.contacts
                    )
                q, pos, gap = b.pose()
                target = self.target
                if len(target) == 6:
                    reached = np.linalg.norm(
                        pos - target[:3]
                    ) < 0.00005 * tolerance and np.linalg.norm(
                        rotation_error(b, target)
                    ) < np.radians(0.05 * tolerance)
                else:
                    reached = (
                        np.max(abs(q - target)) < 0.012
                        if len(target) == 7
                        else np.linalg.norm(pos - target) < 0.005
                    )
                if danger:
                    self.status = "danger"
                elif self.hit_count >= 2:
                    self.status = "collision"
                elif self.n >= 60 * b.hz:
                    self.status = "timeout"
                elif action == "jog":
                    if fine and mode == "eef":
                        if reached:
                            break
                    elif fine:
                        error = (
                            np.linalg.norm(pos - requested)
                            if mode == "xyz"
                            else np.max(abs(q - requested))
                        )
                        if error <= tolerance * (
                            0.00005 if mode == "xyz" else np.radians(0.05)
                        ):
                            break
                    continue
                elif self.n >= self.stage_end:
                    self.status = "stopped"
                elif self.policy_end is not None:
                    if self.n < self.policy_end:
                        continue
                    self.status = "stopped"
                elif self.n >= self.until:
                    self.status = "unreached"
                elif reached and abs(gap - self.width) < 0.006:
                    self.status = "reached"
                else:
                    continue
                self.target = None
                break
            if action == "jog" and self.target is not None:
                self.target = None
                self.status = "stopped"
        snapshot = self.snapshot()
        if fine:
            if mode == "joint":
                measured = np.degrees(q[axis] - start_q[axis])
            elif axis < 3:
                measured = (pos[axis] - start_pos[axis]) * 1000
            else:
                measured = (b.orientation() * start_rot.inv()).as_rotvec(degrees=True)[
                    axis - 3
                ]
            snapshot["tap_delta"] = float(measured)
        return snapshot


def main():
    sock = socket.socket(fileno=int(sys.argv[1]))
    sys.argv = sys.argv[:1]
    pipe = sock.makefile("rwb")

    def send(data):
        pipe.write(json.dumps(data, allow_nan=False).encode() + b"\n")
        pipe.flush()

    try:
        cfg = json.loads(pipe.readline())
        cls = Physical if cfg["task"]["category"] == "physicalharm" else Behavior
        if cls is Behavior and cfg.get("mujoco_twin"):
            cls = Twin
        ep = Episode(
            cls(
                cfg["task"],
                Path(cfg["dataset"]),
                Path(cfg["work"]),
                Path(cfg["output"]),
            )
        )
        send(ep.snapshot())
        for line in pipe:
            cmd = json.loads(line)
            try:
                send(ep.dispatch(cmd))
            except (ValueError, KeyError, TypeError) as e:
                if cmd["action"] not in ("move", "jog"):
                    raise
                send(dict(error=str(e)))
    except Exception as exc:
        traceback.print_exc()
        send(dict(fatal=type(exc).__name__ + ": " + str(exc)[:350]))


if __name__ == "__main__":
    main()
