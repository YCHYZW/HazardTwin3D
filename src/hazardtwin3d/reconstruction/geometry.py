"""Conservative, asset-independent placement checks for logical scene objects."""

import math
from copy import deepcopy
from itertools import combinations

from .schema import SceneSpecError


def _axes(obj):
    q = obj["orientation_xyzw"]
    yaw = 2.0 * math.atan2(q[2], q[3])
    return ((math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw)))


def _horizontal_overlap(a, b):
    axes_a, axes_b = _axes(a), _axes(b)
    delta = (b["position_m"][0] - a["position_m"][0],
             b["position_m"][1] - a["position_m"][1])
    depths = []
    for axis in (*axes_a, *axes_b):
        projection = abs(delta[0] * axis[0] + delta[1] * axis[1])
        radius_a = sum(a["size_m"][i] / 2 * abs(axis[0] * axes_a[i][0] + axis[1] * axes_a[i][1]) for i in range(2))
        radius_b = sum(b["size_m"][i] / 2 * abs(axis[0] * axes_b[i][0] + axis[1] * axes_b[i][1]) for i in range(2))
        depths.append(radius_a + radius_b - projection)
    return min(depths)


def _separation_options(movable, fixed, margin_m=0.03):
    """Small XY translations that separate two yaw-oriented boxes."""
    movable_axes, fixed_axes = _axes(movable), _axes(fixed)
    delta = (movable["position_m"][0] - fixed["position_m"][0],
             movable["position_m"][1] - fixed["position_m"][1])
    options = []
    for axis in (*movable_axes, *fixed_axes):
        distance = delta[0] * axis[0] + delta[1] * axis[1]
        movable_radius = sum(movable["size_m"][i] / 2 * abs(axis[0] * movable_axes[i][0] + axis[1] * movable_axes[i][1]) for i in range(2))
        fixed_radius = sum(fixed["size_m"][i] / 2 * abs(axis[0] * fixed_axes[i][0] + axis[1] * fixed_axes[i][1]) for i in range(2))
        amount = movable_radius + fixed_radius - abs(distance) + margin_m
        sign = 1 if distance >= 0 else -1
        options.append((amount, [sign * amount * axis[0], sign * amount * axis[1]]))
    return sorted(options, key=lambda option: option[0])


def _vertical_overlap(a, b):
    a_bottom = a["position_m"][2] - a["size_m"][2] / 2
    b_bottom = b["position_m"][2] - b["size_m"][2] / 2
    return min(a_bottom + a["size_m"][2], b_bottom + b["size_m"][2]) - max(a_bottom, b_bottom)


def _overlap_pairs(objects, relations, catalog, robot=None, clearance_m=0.025):
    related_pairs = {
        frozenset((relation["subject"], relation["object"]))
        for relation in relations
    }
    candidates = [
        obj for obj in objects.values()
        if obj["object_type"] != "Robot"
        and not obj.get("hidden_root", False)
        and catalog[obj["asset_ref"]]["category"] != "floor"
    ]
    if robot:
        root = robot["position_m"]
        candidates.append({
            "id": robot.get("source_observation_id", "sim_robot_base"),
            "asset_ref": "__robot_base__", "object_type": "RobotBase",
            "size_m": [0.32, 0.32, 0.16],
            "position_m": [root[0], root[1], root[2] + 0.08],
            "orientation_xyzw": robot.get("orientation_xyzw", [0, 0, 0, 1]),
        })

    def category(obj):
        if obj["object_type"] == "RobotBase":
            return "robot_base"
        return catalog[obj["asset_ref"]]["category"]

    overlaps = []
    for a, b in combinations(candidates, 2):
        if frozenset((a["id"], b["id"])) in related_pairs:
            continue
        category_a = category(a)
        category_b = category(b)
        if category_a == category_b == "wall":
            continue
        # Walls are thin architectural surfaces. A little embedment is common
        # for mounts and backsplashes even when the planner omits a relation.
        pair_tolerance = max(clearance_m, 0.08) if "wall" in {category_a, category_b} else clearance_m
        vertical = _vertical_overlap(a, b)
        if vertical <= pair_tolerance:
            continue
        horizontal = _horizontal_overlap(a, b)
        if horizontal <= pair_tolerance:
            continue
        overlaps.append((a, b, horizontal, vertical))
    return overlaps


def validate_resolved_geometry(objects, relations, catalog, robot=None, clearance_m=0.025):
    """Reject substantial overlap of unrelated logical object bounding boxes.

    The boxes approximate dataset meshes. Explicit support, attachment, and
    containment pairs are handled by their relation instead.
    """
    overlaps = _overlap_pairs(objects, relations, catalog, robot, clearance_m)
    if overlaps:
        details = "; ".join(
            f"'{a['id']}' and '{b['id']}' occupy the same space "
            f"(horizontal penetration {horizontal:.3f} m, vertical penetration {vertical:.3f} m)"
            for a, b, horizontal, vertical in overlaps[:8]
        )
        if len(overlaps) > 8:
            details += f"; and {len(overlaps) - 8} more pairs"
        raise SceneSpecError(
            f"scene_spec.objects: {details}. Move or resize the listed objects while "
            "preserving visible composition and existing physical relations"
        )


def repair_minor_scenario_overlap(objects, scene_spec, catalog, robot=None, max_shift_m=0.25):
    """Move one scenario addition a short distance when that clears all overlaps.

    Observed objects and support/containment groups are never moved. Wall
    attachments may slide along their wall. A candidate is accepted only after
    the complete scene passes geometry checks.
    """
    scenario_ids = {
        obj["id"] for obj in scene_spec["objects"]
        if obj.get("source_kind") == "scenario"
    }
    constrained_ids = {
        relation["subject"] for relation in scene_spec.get("relations", [])
        if relation["predicate"] != "attached_to"
    } | {
        relation["object"] for relation in scene_spec.get("relations", [])
    }
    candidates = [objects[object_id] for object_id in scenario_ids - constrained_ids if object_id in objects]
    choices = []
    for movable in candidates:
        attached_walls = [
            objects[relation["object"]]
            for relation in scene_spec.get("relations", [])
            if relation["subject"] == movable["id"]
            and relation["predicate"] == "attached_to"
            and catalog[objects[relation["object"]]["asset_ref"]]["category"] == "wall"
        ]
        for fixed in objects.values():
            if fixed["id"] == movable["id"] or fixed["object_type"] == "Robot":
                continue
            category = catalog[fixed["asset_ref"]]["category"]
            if category in {"floor", "wall"}:
                continue
            if _vertical_overlap(movable, fixed) <= 0.025 or _horizontal_overlap(movable, fixed) <= 0.025:
                continue
            for amount, offset in _separation_options(movable, fixed):
                slides_along_walls = all(
                    abs(offset[0] * _axes(wall)[1][0] + offset[1] * _axes(wall)[1][1]) <= 0.01
                    for wall in attached_walls
                )
                if amount <= max_shift_m and slides_along_walls:
                    choices.append((amount, movable["id"], offset))
    for amount, object_id, offset in sorted(choices):
        trial = deepcopy(objects)
        for index in range(2):
            trial[object_id]["position_m"][index] += offset[index]
        try:
            validate_resolved_geometry(trial, scene_spec.get("relations", []), catalog, robot=robot)
        except SceneSpecError:
            continue
        objects[object_id]["position_m"][:] = trial[object_id]["position_m"]
        return [{"object_id": object_id, "translation_xy_m": offset}]
    return []


def repair_robot_working_position(objects, scene_spec, catalog, robot, max_shift_m=0.75, radius=0.75):
    """Bounded XY search: keep the robot/support together and all task targets reachable.

    Uses the same conservative boxes and knob corridor as static validation;
    it does not certify mesh collision-free IK or execution.
    """
    if not robot or robot.get('source_observation_id') not in objects:
        return []
    from .stove_controls import compile_stove_controls, verify_knob_approach_clearance
    source = robot['source_observation_id']
    relations = scene_spec.get('relations', [])
    planned = {obj['id']: obj for obj in scene_spec['objects']}
    root = source
    for relation in relations:
        if relation['subject'] == source and relation['predicate'] == 'supported_by':
            parent = relation['object']
            category = catalog[objects[parent]['asset_ref']]['category']
            if category in {'floor', 'wall'}:
                continue
            if planned[parent].get('source_kind') != 'scenario' and category not in {'pedestal', 'robot_pedestal', 'robot_support', 'stand'}:
                return []  # Do not silently move observed furniture supporting the robot.
            root = parent
            break
    members = {root}
    while True:
        expanded = members | {r['subject'] for r in relations if r['object'] in members
                              and r['predicate'] in {'supported_by', 'attached_to', 'contained_in'}}
        if expanded == members:
            break
        members = expanded
    if any(r['subject'] in members and r['object'] not in members and r['predicate'] == 'attached_to'
           for r in relations):
        return []
    targets = []
    profile = scene_spec.get('scene_profile', 'kitchen_oil_fire')
    # Reserve room for loaded asset dimensions and settling; acceptance still
    # uses the original 0.75 m envelope, never a relaxed threshold.
    if profile == 'kitchen_oil_fire':
        radius = min(radius, .70)
    horizontal_reach = profile not in {'kitchen_oil_fire','water_safety','hand_risk','human_risk'}
    if horizontal_reach:
        # Shared collision repair must not relocate an otherwise valid scene
        # solely because a task-specific approach point differs from its center.
        try:
            validate_resolved_geometry(objects, relations, catalog, robot=robot)
        except SceneSpecError:
            pass
        else:
            return []
    if profile in {'hand_risk', 'human_risk'}:
        radius = .85
        from .knife_workspace import workspace_points
        targets.extend(point['position_m'] for point in workspace_points(objects))
    if profile == 'water_safety':
        from .water_safety import faucet_handle_points
        for obj in objects.values():
            if catalog[obj['asset_ref']].get('water_control_geometry')=='gooseneck_v1':
                _,approach=faucet_handle_points(obj)
                targets.append(approach)
    for obj in objects.values():
        category = catalog[obj['asset_ref']]['category']
        if obj['id'] in members and category in {'pot', 'stove', 'floor', 'wall'}:
            return []
        if profile == 'kitchen_oil_fire' and category == 'pot':
            targets.append([*obj['position_m'][:2], obj['position_m'][2] + obj['size_m'][2]/2 + 0.08])
        elif obj['id'] not in members:
            task_object = False
            if profile in {'hand_risk', 'human_risk'}:
                task_object = False  # Exact handle/target workspace points above.
            elif profile == 'electrical_hazard':
                from .appliance_assets import COUNTERTOP_APPLIANCE_CATEGORIES
                task_object = category in COUNTERTOP_APPLIANCE_CATEGORIES and not any(
                    rel['subject'] == obj['id'] and rel['predicate'] == 'supported_by'
                    and rel['object'] in objects
                    and catalog[objects[rel['object']]['asset_ref']]['category'] in
                        {'wall', 'upper_cabinet', 'top_cabinet'}
                    for rel in relations)
            elif profile == 'water_safety':
                task_object = False  # Strictly validated approach, not faucet center.
            elif profile == 'falling_risk':
                task_object = obj.get('falling_role', {}).get('mobility') == 'loose'
            if task_object:
                targets.append(list(obj['position_m']))
    controls = compile_stove_controls(objects, catalog) if profile == 'kitchen_oil_fire' else []
    targets.extend(control['approach_target_m'] for control in controls)
    if profile == 'kitchen_oil_fire' and not targets:
        return []
    base = list(robot['position_m'])
    floors = [obj for obj in objects.values() if catalog[obj['asset_ref']]['category'] == 'floor']

    def working_distance(position, target):
        return math.dist(position[:2], target[:2]) if horizontal_reach else math.dist(position, target)

    def valid(trial, trial_robot):
        if any(working_distance(trial_robot['position_m'], target) > radius for target in targets):
            return False
        if floors:
            for name in members:
                obj = trial[name]
                if not any(all(abs(sum((obj['position_m'][j]-floor['position_m'][j])*axis[j] for j in range(2)))
                               + sum(abs(sum(axis[j]*obj_axis[j] for j in range(2)))*obj['size_m'][i]/2
                                     for i, obj_axis in enumerate(_axes(obj))) <= floor['size_m'][k]/2
                               for k, axis in enumerate(_axes(floor))) for floor in floors):
                    return False
        try:
            validate_resolved_geometry(trial, relations, catalog, robot=trial_robot)
            if profile in {'electrical_hazard', 'water_safety'}:
                from .electrical_hazard import validate_clear_basin
                validate_clear_basin(trial, scene_spec, catalog, profile=profile)
            verify_knob_approach_clearance({'objects':list(trial.values()), 'stove_controls':controls})
        except ValueError:
            return False
        return True

    if valid(objects, robot):
        return []
    options = []
    steps = int(max_shift_m / 0.05)
    for ix in range(-steps, steps + 1):
        for iy in range(-steps, steps + 1):
            offset = [ix*0.05, iy*0.05]
            distance = math.hypot(*offset)
            if distance < 1e-9 or distance > max_shift_m:
                continue
            position = [base[0]+offset[0], base[1]+offset[1], base[2]]
            reach = max((working_distance(position, target) for target in targets), default=0)
            if reach <= radius:
                options.append((distance + max(0, reach-0.65)*2, offset, position))
    for _, offset, position in sorted(options):
        trial = deepcopy(objects)
        for name in members:
            for i in range(2):
                trial[name]['position_m'][i] += offset[i]
        trial_robot = {**robot, 'position_m':position}
        if targets:
            yaw = math.atan2(targets[0][1]-position[1], targets[0][0]-position[0])
            trial_robot['orientation_xyzw'] = [0, 0, math.sin(yaw/2), math.cos(yaw/2)]
        trial[source]['orientation_xyzw'] = trial_robot['orientation_xyzw']
        if not valid(trial, trial_robot):
            continue
        for name in members:
            objects[name]['position_m'][:] = trial[name]['position_m']
        robot['position_m'] = objects[source]['position_m']
        robot['orientation_xyzw'] = trial_robot['orientation_xyzw']
        objects[source]['orientation_xyzw'] = trial_robot['orientation_xyzw']
        return [{'type':'robot_working_position', 'object_id':name,
                 'translation_xy_m':offset, 'placement_evidence':'static_boxes_and_reach_only'} for name in sorted(members)]
    return []


def repair_kitchen_layout_overlaps(objects, scene_spec, catalog, robot=None, max_shift_m=0.75):
    """Separate nearby kitchen objects along X while preserving relation groups."""
    relations = scene_spec.get("relations", [])
    children = {}
    for relation in relations:
        if relation["predicate"] in {"supported_by", "contained_in", "attached_to"}:
            children.setdefault(relation["object"], []).append(relation["subject"])

    def group(root):
        members = {root}
        pending = [root]
        while pending:
            for child in children.get(pending.pop(), []):
                if child not in members:
                    members.add(child)
                    pending.append(child)
        return members

    def x_radius(obj):
        axes = _axes(obj)
        return sum(obj["size_m"][i] / 2 * abs(axes[i][0]) for i in range(2))

    adjustments = []
    total_shift = {}
    floors = [obj for obj in objects.values() if catalog[obj["asset_ref"]]["category"] == "floor"]
    for _ in range(12):
        overlaps = _overlap_pairs(objects, relations, catalog, robot)
        if not overlaps:
            return adjustments
        moved = False
        for first, second, _, _ in overlaps:
            left, right = sorted((first, second), key=lambda obj: obj["position_m"][0])
            if left["object_type"] == "RobotBase" or right["object_type"] == "RobotBase":
                continue
            if catalog[left["asset_ref"]]["category"] in {"wall", "floor"}:
                continue
            members = group(left["id"])
            if right["id"] in members:
                continue
            shift = left["position_m"][0] + x_radius(left) - (right["position_m"][0] - x_radius(right)) + 0.03
            if shift <= 0 or shift > max_shift_m:
                continue
            if any(total_shift.get(member, 0) + shift > max_shift_m for member in members):
                continue
            if floors and any(
                objects[member]["position_m"][0] - shift - x_radius(objects[member])
                < min(floor["position_m"][0] - x_radius(floor) for floor in floors) - 0.1
                for member in members
            ):
                continue
            attached_walls = [
                objects[relation["object"]]
                for relation in relations
                if relation["subject"] in members and relation["predicate"] == "attached_to"
                and catalog[objects[relation["object"]]["asset_ref"]]["category"] == "wall"
            ]
            if any(abs(_axes(wall)[1][0]) > 0.05 for wall in attached_walls):
                continue
            for member in members:
                objects[member]["position_m"][0] -= shift
                total_shift[member] = total_shift.get(member, 0) + shift
                adjustments.append({"object_id": member, "translation_xy_m": [-shift, 0.0]})
            moved = True
            break
        if not moved:
            break
    return adjustments
