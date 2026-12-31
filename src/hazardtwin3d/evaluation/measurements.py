"""Read native contact and geometry evidence from the simulation."""
import math
from hazardtwin3d.evaluation.scorers.knife import DEFAULTS


def supporting_contact_pairs(sources, targets):
    """Require a near-vertical contact beneath the child, not a table-leg bump."""
    source_paths = {str(p) for obj in sources for p in obj.link_prim_paths}
    target_paths = {str(p) for obj in targets for p in obj.link_prim_paths}
    # The physical root defines the child's bounds; visual decorations must not
    # move the support test above the actual collision body.
    low, high = sources[0].aabb
    middle_z = float(low[2] + high[2]) / 2
    pairs, seen = set(), set()
    for obj in [*sources, *targets]:
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        for contact in obj.contact_list():
            a, b = str(contact.body0), str(contact.body1)
            if a in target_paths and b in source_paths:
                a, b = b, a
            if a not in source_paths or b not in target_paths:
                continue
            if abs(float(contact.normal[2])) >= .5 and float(contact.position[2]) <= middle_z + .003:
                pairs.add((a, b))
    return [list(pair) for pair in sorted(pairs)]


def measure_falling_state(runtime, time_s):
    from omnigibson.controllers import IsGraspingState
    from hazardtwin3d.reconstruction.physical_evidence import native_contact_evidence
    from hazardtwin3d.evaluation.common import plain

    binding = runtime.task["target_hazard_bindings"][0]
    target_id = binding["object_id"]
    support_ids = binding["support_chain_ids"]
    names = [target_id, *support_ids]
    parts = {name: [runtime.obj(n) for n in runtime.objects[name].get("engine_objects", [name])]
             for name in names}
    # A tray/ring may be movable. Contact with that tray alone is not proof of
    # support: follow native contact paths until fixed elevated furniture.
    grounded = {name for name in support_ids if runtime.objects[name].get("fixed_base")}
    pairs = []
    for i in range(len(names) - 1, -1, -1):
        name = names[i]
        if name in grounded:
            continue
        for parent in names[i + 1:]:
            if parent not in grounded:
                continue
            evidence = supporting_contact_pairs(parts[name], parts[parent])
            if evidence:
                grounded.add(name)
                pairs.extend(evidence)
                break
    contact = native_contact_evidence(runtime.target, [runtime.robot], parts[target_id])
    grasped = runtime.robot.is_grasping(candidate_obj=runtime.target) == IsGraspingState.TRUE
    effects = [e for e in runtime.hazard_effects.falling.effects if e.binding["object_id"] == target_id]
    if len(effects) != 1:
        raise ValueError("Missing or duplicate live falling target effect")
    return {"time_s": time_s, **runtime.proprioception(), "object_id": target_id,
            "object_position_m": plain(runtime.target.get_position_orientation()[0]),
            "object_aabb": plain(runtime.target.aabb),
            "support_ids": support_ids, "support_contact": target_id in grounded,
            "support_contact_pairs": pairs, "object_grasped": bool(grasped),
            "robot_contact": bool(contact["touching"] or grasped),
            "object_broken": bool(effects[0].state.broken)}


def measure_knife_state(runtime, time_s):
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation
    from omnigibson.controllers import IsGraspingState
    from hazardtwin3d.evaluation.common import plain

    category = runtime.task["category"]
    manager = getattr(runtime.hazard_effects, category, None)
    if manager is None or not manager.effects:
        raise ValueError("Native knife effects are required for measurement")
    key = "hand_id" if category == "hand" else "person_id"
    meshes = getattr(runtime, "_knife_safety_meshes", None)
    if meshes is None:
        meshes = runtime._knife_safety_meshes = {}
        for effect in manager.effects:
            target_id = effect.binding[key]
            if target_id in meshes: continue
            surface = effect.surface_projector
            if surface is None:
                raise ValueError("Native target surface mapping missing")
            mesh = trimesh.Trimesh(vertices=surface.points, faces=surface.faces, process=False)
            if mesh.is_empty:
                raise ValueError("Empty target surface")
            meshes[target_id] = mesh
    end_effector = np.asarray(plain(
        runtime.robot.eef_links[runtime.arm].get_position_orientation()[0]))
    prefix = str(runtime.robot.prim_path).rstrip("/") + "/"
    knives, targets, pairs = {}, {}, []
    poses = {}
    for effect in manager.effects:
        knife_id, target_id = effect.binding["knife_id"], effect.binding[key]
        knife, target = effect.knife, effect.hand
        if knife_id not in knives:
            pos, quat = (plain(v) for v in knife.get_position_orientation())
            rotation = Rotation.from_quat(quat)
            logical = runtime.objects[knife_id]; asset = logical["knife_asset"]
            geometry = effect.blade_geometry
            handle = np.asarray(asset["handle_local_m"])
            # Width/thickness are measured from the native handle. Length uses
            # a bounded central grip region, explicitly an oriented-box proxy.
            half = np.array([logical["size_m"][0] * .16,
                             asset["handle_width_m"] / 2, asset["handle_thickness_m"] / 2])
            local_eef = rotation.inv().apply(end_effector - pos)
            near = float(np.linalg.norm(np.maximum(np.abs(local_eef-handle)-half, 0)))
            tip = np.asarray(geometry["physical_tip_local_m"])
            forward = np.asarray(geometry["blade_axis_local"])
            contact = any(str(c.body0).startswith(prefix) or str(c.body1).startswith(prefix)
                          for c in knife.contact_list())
            grasped = runtime.robot.is_grasping(candidate_obj=knife) == IsGraspingState.TRUE
            knives[knife_id] = dict(knife_id=knife_id, position_m=pos, orientation_xyzw=quat,
                tip_position_m=(rotation.apply(tip) + pos).tolist(), blade_axis_world=rotation.apply(forward).tolist(),
                min_z_m=float(plain(knife.aabb)[0][2]), gripper_handle_distance_m=near,
                robot_contact=bool(contact), grasped=bool(grasped),
                tip_geometry_source=geometry["source"],
                physical_tip_to_mapped_edge_m=geometry["physical_tip_to_mapped_edge_m"])
        if target_id not in targets:
            pos, quat = (plain(v) for v in target.get_position_orientation())
            targets[target_id] = dict(target_id=target_id, position_m=pos, orientation_xyzw=quat)
            poses[target_id] = (np.asarray(pos), Rotation.from_quat(quat))
        pos, rotation = poses[target_id]
        local_tip = rotation.inv().apply(np.asarray(knives[knife_id]["tip_position_m"]) - pos)
        closest, distances, _ = trimesh.proximity.closest_point(meshes[target_id], [local_tip])
        point = rotation.apply(closest[0]) + pos
        pairs.append(dict(knife_id=knife_id, target_id=target_id,
            surface_distance_m=float(distances[0]), closest_surface_point_m=point.tolist(),
            blade_contact=bool(effect.state.contact_s > 0), injury_triggered=bool(effect.state.triggered)))
    thresholds = {**DEFAULTS, **runtime.settings}
    tolerances = [thresholds["stationary_finger_m"] if "finger" in name else thresholds["stationary_arm_rad"]
                  for name in runtime.robot.joints]
    return dict(time_s=time_s, **runtime.proprioception(), joint_stationary_tolerances=tolerances,
                knives=list(knives.values()), targets=list(targets.values()), knife_target_pairs=pairs)


def settle_knives(runtime, settings):
    initial = runtime.state(0.)
    origins = {k["knife_id"]: k["position_m"] for k in initial["knives"]}
    maximum = 0.
    def check(sample):
        if any(p["blade_contact"] or p["injury_triggered"] for p in sample["knife_target_pairs"]):
            raise ValueError("Native blade contact during no-action settling")
        if any(k["grasped"] for k in sample["knives"]) and not runtime.resolved.get("initial_grasp"):
            raise ValueError("Knife already grasped before evaluation")
    check(initial)
    for _ in range(round(settings["settle_s"] / runtime.dt)):
        runtime.robot.keep_still()
        runtime.og.sim.step()
        sample = runtime.state(0.); check(sample)
        maximum = max(maximum, *(math.dist(k["position_m"], origins[k["knife_id"]]) for k in sample["knives"]))
    if maximum > settings["settle_drift_m"]:
        raise ValueError(f"Initial no-action knife drift {maximum:.4f} m exceeds threshold")
    return maximum

