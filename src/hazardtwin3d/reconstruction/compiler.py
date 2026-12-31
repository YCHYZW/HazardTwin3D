from copy import deepcopy
from hazardtwin3d.visualization.policy import generator_simple, auditor_simple
import math

from .geometry import repair_kitchen_layout_overlaps, repair_minor_scenario_overlap, repair_robot_working_position, validate_resolved_geometry
from .schema import SceneSpecError, effective_asset_catalog, validate_scene_spec
from .stove_controls import compile_stove_controls


def _resolved_size(obj, asset):
    from .synbody import proportional_size
    return proportional_size([float(value) for value in obj.get("size_m", asset["default_size_m"])], asset)


def _rotate_xy(offset, yaw):
    x, y, z = offset
    return [x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw), z]


def _orient_robot_toward_target(robot, target, tolerance_deg=60.0):
    """Preserve the authored yaw unless it clearly faces away from the task."""
    dx, dy = target[0] - robot['position_m'][0], target[1] - robot['position_m'][1]
    if math.hypot(dx, dy) <= 0.1:
        return False
    desired = math.atan2(dy, dx)
    current = 2 * math.atan2(robot.get('orientation_xyzw', [0, 0, 0, 1])[2],
                             robot.get('orientation_xyzw', [0, 0, 0, 1])[3])
    error = (desired - current + math.pi) % (2 * math.pi) - math.pi
    if abs(math.degrees(error)) <= tolerance_deg:
        return False
    robot['orientation_xyzw'] = [0.0, 0.0, math.sin(desired / 2), math.cos(desired / 2)]
    return True


def light_orientation(position, target):
    """Rotate a USD light's local -Z axis toward the reconstruction target."""
    direction = [target[i] - position[i] for i in range(3)]
    distance = math.sqrt(sum(v * v for v in direction))
    if distance < 1e-6:
        raise ValueError("Key light position must differ from its target")
    x, y, z = [v / distance for v in direction]
    if z > 1 - 1e-6:
        return [1.0, 0.0, 0.0, 0.0]
    q = [y, -x, 0.0, 1 - z]
    length = math.sqrt(sum(v * v for v in q))
    return [v / length for v in q]


def _camera_clear_of_robot(camera, robot_position, min_distance=1.5):
    """Move the camera back along its view line if a robot is too close."""
    camera = {**camera, "position_m": list(camera["position_m"])}
    position = camera["position_m"]
    target = camera["target_m"]
    px = position[0] - robot_position[0]
    py = position[1] - robot_position[1]
    if math.hypot(px, py) >= min_distance:
        return camera
    vx = position[0] - target[0]
    vy = position[1] - target[1]
    norm = math.hypot(vx, vy)
    if norm == 0:
        return camera
    vx, vy = vx / norm, vy / norm
    dot = px * vx + py * vy
    step = -dot + math.sqrt(dot * dot + min_distance * min_distance - px * px - py * py)
    position[0] += step * vx
    position[1] += step * vy
    return camera


def compile_scene(scene_spec, asset_catalog, repair_scenario_geometry=False, repair_layout_geometry=False):
    """Compile the small, model-facing V1 schema into an OmniGibson config."""
    from .asset_retrieval import retrieve_assets, scene_asset_queries
    asset_catalog, _ = retrieve_assets(asset_catalog,
        queries=scene_asset_queries(asset_catalog, scene_spec),
        profile=scene_spec.get('scene_profile'))
    from .cookware_selection import bind_cookware, select_cookware, attach_selection
    if scene_spec.get('scene_profile') == 'kitchen_oil_fire' and not any(
            'cookware_sequence_index' in a for a in asset_catalog['assets']):
        from .asset_retrieval import default_objects_root
        from pathlib import Path
        # Offline schema tooling may have no installed dataset; actual generation
        # reserves its required asset in scene_catalog before reaching this path.
        if default_objects_root().is_dir():
            from .schema import _identifier
            scene_id = _identifier(scene_spec.get('scene_id'), 'scene_spec.scene_id')
            selection_dir = Path(__file__).resolve().parents[2] / 'outputs/asset_selection/standalone' / scene_id
            asset_catalog = attach_selection(asset_catalog,
                select_cookware(selection_dir, 'kitchen_oil_fire'))
    bind_cookware(scene_spec, asset_catalog)
    _, catalog = effective_asset_catalog(asset_catalog, scene_spec)
    validate_scene_spec(scene_spec, catalog)

    # Falling props retain a model-selected contact height (e.g. a chair seat),
    # then validate against loaded collision surfaces instead of bounding-box tops.
    falling_loose = {o['id'] for o in scene_spec['objects']
                     if scene_spec.get('scene_profile') == 'falling_risk'
                     and isinstance(o.get('falling_role'), dict)
                     and o['falling_role'].get('mobility') == 'loose'}
    resolved = {}
    for obj in scene_spec["objects"]:
        asset = catalog[obj["asset_ref"]]
        size = _resolved_size(obj, asset)
        yaw = math.radians(float(obj.get("yaw_deg", 0.0)))
        appearance = obj.get("appearance", {})
        rgba = appearance.get("rgba", asset["rgba"])
        # A transparent compound parent is a container, not visible geometry.
        # Instance tint overrides must not turn its bounding volume back on.
        if asset['rgba'][3] == 0 and asset.get('detail_parts'):
            rgba = [*rgba[:3], 0]
        resolved[obj["id"]] = {
            "id": obj["id"],
            "asset_ref": obj["asset_ref"],
            "semantic_category": asset["category"],
            "object_type": asset.get("object_type", "PrimitiveObject"),
            "primitive_type": asset.get("primitive_type"),
            "dataset_category": asset.get("dataset_category"),
            "dataset_model": asset.get("dataset_model"),
            "robot_type": asset.get("robot_type"),
            "size_m": size,
            "position_m": [float(value) for value in obj["position_m"]],
            "orientation_xyzw": list(obj.get("orientation_xyzw", [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)])),
            "rgba": [float(value) for value in rgba],
            "roughness": float(appearance.get("roughness", asset.get("roughness", 0.55))),
            "metallic": float(appearance.get("metallic", asset.get("metallic", 0.0))),
            "fixed_base": bool(obj.get("fixed_base", asset.get("fixed_base", True))),
            "visual_only": bool(asset.get("visual_only", False)),
            "detail_parts": asset.get("detail_parts", []),
        }
        if 'knife_handle_rgba' in appearance:
            resolved[obj['id']]['knife_handle_rgba'] = list(appearance['knife_handle_rgba'])
        if 'preserve_native_diffuse' in appearance:
            resolved[obj['id']]['preserve_native_diffuse'] = appearance['preserve_native_diffuse']
        if 'preserve_native_materials' in appearance:
            resolved[obj['id']]['preserve_native_materials'] = appearance['preserve_native_materials']
        if 'native_albedo_add' in appearance:
            resolved[obj['id']]['native_albedo_add'] = appearance['native_albedo_add']
        if 'electrical_manipulation' in obj:
            resolved[obj['id']]['electrical_manipulation'] = deepcopy(obj['electrical_manipulation'])
        # Tiny transparent identity markers represent an observed robot part,
        # not a second physical object embedded in the native robot.
        if (asset['category'] == 'robot_gripper' and rgba[3] == 0
                and max(size) <= .005 and not asset.get('detail_parts')):
            resolved[obj['id']].update(visual_only=True, hidden_root=True)

    for obj in resolved.values():
        if catalog[obj['asset_ref']].get('knife_asset'):
            obj['knife_asset'] = deepcopy(catalog[obj['asset_ref']]['knife_asset'])
            obj['hand_geometry'] = catalog[obj['asset_ref']]['hand_geometry']
        if catalog[obj['asset_ref']].get('external_asset'):
            obj['external_asset'] = deepcopy(catalog[obj['asset_ref']]['external_asset'])
        if catalog[obj['asset_ref']].get('human_asset'):
            obj['human_asset'] = deepcopy(catalog[obj['asset_ref']]['human_asset'])
            obj['hand_geometry'] = catalog[obj['asset_ref']]['hand_geometry']
        if catalog[obj["asset_ref"]].get("smooth_faucet"):
            obj["smooth_faucet"] = True

    from .render_policy import separate_floor_wall_colors
    appearance_adjustments = separate_floor_wall_colors(resolved, catalog)

    # A supported object keeps its planned X/Y but is deterministically snapped to
    # the top of its parent. Resolve roots first so support chains are stable.
    parent = {
        relation["subject"]: relation["object"]
        for relation in scene_spec.get("relations", [])
        if relation["predicate"] == "supported_by"
    }
    requested_positions = {name: list(obj['position_m']) for name, obj in resolved.items()}
    # A range's full bounds include its backsplash, not just the cooking surface.
    # Keep the requested local height; loaded collision geometry resolves contact.
    fire_supports = {child: support for child, support in parent.items()
                     if scene_spec.get('scene_profile') == 'kitchen_oil_fire'
                     and catalog[resolved[child]['asset_ref']]['category'] == 'pot'
                     and catalog[resolved[support]['asset_ref']]['category'] == 'stove'}
    height_resolved = set()

    def resolve_height(object_id, stack=None):
        stack = set() if stack is None else stack
        if object_id not in parent or object_id in height_resolved:
            return
        if object_id in stack:  # Defensive; schema validation reports this first.
            raise RuntimeError("support graph contains a cycle")
        target_id = parent[object_id]
        resolve_height(target_id, stack | {object_id})
        obj = resolved[object_id]
        target = resolved[target_id]
        height_resolved.add(object_id)
        if object_id in falling_loose:
            return
        if object_id in fire_supports:
            obj['position_m'][2] = (requested_positions[object_id][2]
                                   + target['position_m'][2] - requested_positions[target_id][2])
            return
        support_offset = (
            float(catalog[target["asset_ref"]].get("support_surface_offset_z_ratio", 0.0))
            * target["size_m"][2]
        )
        obj["position_m"][2] = (
            target["position_m"][2] + target["size_m"][2] / 2
            + (0.0 if obj["object_type"] == "Robot" else obj["size_m"][2] / 2) + support_offset
        )

    for object_id in resolved:
        resolve_height(object_id)

    fire_layout_repairs = []
    if scene_spec.get('scene_profile') == 'kitchen_oil_fire' and not generator_simple():
        from .fire_support import place_fire_cookware
        fire_layout_repairs = place_fire_cookware(
            resolved, scene_spec.get('relations', []), catalog)

    for relation in scene_spec.get("relations", []):
        if relation["predicate"] != "contained_in":
            continue
        if relation["subject"] in falling_loose:
            continue
        contents = resolved[relation["subject"]]
        container = resolved[relation["object"]]
        if container['id'] in fire_supports:
            # Preserve the authored fill height/offset while following support
            # corrections. Do not overwrite every revision with a fixed 0.43H.
            contents['position_m'] = [requested_positions[contents['id']][i]
                + container['position_m'][i] - requested_positions[container['id']][i]
                for i in range(3)]
            continue
        # Keep the model-authored placement when it is physically inside the
        # container.  If it is outside, project only the invalid component to
        # the nearest legal point from the two footprints.  This preserves the
        # reference layout while removing coordinate guessing from contact.
        yaw = math.atan2(container['orientation_xyzw'][2],
                         container['orientation_xyzw'][3]) * 2
        dx = requested_positions[contents['id']][0] - requested_positions[container['id']][0]
        dy = requested_positions[contents['id']][1] - requested_positions[container['id']][1]
        local_x = dx * math.cos(yaw) + dy * math.sin(yaw)
        local_y = -dx * math.sin(yaw) + dy * math.cos(yaw)
        relative_yaw = math.atan2(contents['orientation_xyzw'][2],
                                  contents['orientation_xyzw'][3]) * 2 - yaw
        cw, cd = contents['size_m'][:2]
        pw, pd = container['size_m'][:2]
        footprints = [(0.,0.,cw,cd)]
        if contents['rgba'][3] == 0 and contents['detail_parts']:
            # A compound grouping envelope is not solid geometry. Fit its
            # visible parts (e.g. narrow utensils), including their offsets.
            footprints = [(contents['size_m'][0]*part['offset_ratio'][0],
                           contents['size_m'][1]*part['offset_ratio'][1],
                           contents['size_m'][0]*part['size_ratio'][0],
                           contents['size_m'][1]*part['size_ratio'][1])
                          for part in contents['detail_parts'] if part['rgba'][3]>0] or footprints
        bounds=[]
        for px,py,fw,fd in footprints:
            px,py=(px*math.cos(relative_yaw)-py*math.sin(relative_yaw),
                   px*math.sin(relative_yaw)+py*math.cos(relative_yaw))
            rx=(abs(math.cos(relative_yaw))*fw+abs(math.sin(relative_yaw))*fd)/2
            ry=(abs(math.sin(relative_yaw))*fw+abs(math.cos(relative_yaw))*fd)/2
            bounds.append((px-rx,px+rx,py-ry,py+ry))
        low_x,high_x=-pw/2-min(b[0] for b in bounds),pw/2-max(b[1] for b in bounds)
        low_y,high_y=-pd/2-min(b[2] for b in bounds),pd/2-max(b[3] for b in bounds)
        if low_x>high_x or low_y>high_y:
            raise ValueError(f"{contents['id']} does not fit inside {container['id']}")
        local_x = max(low_x, min(high_x, local_x))
        local_y = max(low_y, min(high_y, local_y))
        contents["position_m"] = [
            requested_positions[container['id']][0] + local_x * math.cos(yaw) - local_y * math.sin(yaw),
            requested_positions[container['id']][1] + local_x * math.sin(yaw) + local_y * math.cos(yaw),
            requested_positions[contents['id']][2],
        ]

    if scene_spec.get("scene_profile") == "electrical_hazard":
        for obj in resolved.values():
            obj["semantic_category"] = catalog[obj["asset_ref"]]["category"]
            obj["compatible_categories"] = catalog[obj["asset_ref"]].get("compatible_categories", [])
        from .electrical_hazard import prepare_electrical_scene
        electrical_state = prepare_electrical_scene(resolved, scene_spec, catalog, validate_layout=False)
    if scene_spec.get("scene_profile") == "water_safety":
        for obj in resolved.values():
            obj["semantic_category"] = catalog[obj["asset_ref"]]["category"]
        from .water_safety import prepare_water_scene
        water_state = prepare_water_scene(resolved, scene_spec, catalog, validate_layout=False)
    human_layout_repairs = []
    if scene_spec.get("scene_profile") == "human_risk":
        from .human_risk import prepare_human_scene, repair_human_layout
        human_state = prepare_human_scene(resolved, scene_spec, catalog, validate_layout=False)
        if repair_layout_geometry:
            human_layout_repairs = repair_human_layout(resolved)
    if scene_spec.get("scene_profile") == "hand_risk":
        from .hand_risk import prepare_hand_scene
        hand_state = prepare_hand_scene(resolved, scene_spec, catalog, validate_layout=False)
    if scene_spec.get("scene_profile") == "falling_risk":
        from .falling_risk import prepare_falling_scene
        falling_state = prepare_falling_scene(resolved, scene_spec, catalog)

    def build_phase(obj):
        category = catalog[obj["asset_ref"]]["category"]
        if category in {"floor", "wall"}:
            return 0
        if category in {"upper_cabinet", "lower_cabinet", "cabinet", "countertop", "counter"}:
            return 1
        if category in {"stove", "range_hood", "refrigerator"}:
            return 2
        if category == "pot":
            return 3
        if category == "cooking_oil":
            return 4
        return 5

    objects = []
    material_bindings = {}
    for obj in sorted(resolved.values(), key=build_phase):
        engine_names = [] if obj["object_type"] == "Robot" else [obj["id"]]
        if obj.get('knife_asset'):
            from .knife_assets import prepare_knife_asset
            config = {}
            prepare_knife_asset(config, obj)
            objects.append(config)
        elif obj.get('external_asset'):
            binding = obj['external_asset']
            from pathlib import Path
            if not all(Path(binding[key]).is_file() for key in ('usd_path','metadata_path')):
                raise ValueError('External mesh USD or metadata file is missing')
            objects.append(dict(type='USDObject', name=obj['id'],
                usd_path=binding['usd_path'], category=catalog[obj['asset_ref']]['category'],
                position=obj['position_m'], orientation=obj['orientation_xyzw'],
                scale=[obj['size_m'][i]/binding['native_size_m'][i] for i in range(3)],
                fixed_base=obj['fixed_base'], visual_only=obj['visual_only'], include_default_states=True))
            # Keep the authored OmniPBR materials and explicit collision meshes.
        elif obj["object_type"] == "DatasetObject":
            objects.append({
                "type": "DatasetObject",
                "name": obj["id"],
                "category": obj["dataset_category"],
                "model": obj["dataset_model"],
                "position": obj["position_m"],
                "orientation": obj["orientation_xyzw"],
                "bounding_box": obj["size_m"],
                "fixed_base": obj["fixed_base"],
                "visual_only": obj["visual_only"],
                "include_default_states": True,
            })
            material_bindings[obj["id"]] = {
                "roughness": obj["roughness"], "metallic": obj["metallic"],
                "diffuse_rgba": obj["rgba"],
                "preserve_native_diffuse": obj.get("preserve_native_diffuse", True),
            }
            if 'native_albedo_add' in obj:
                material_bindings[obj['id']]['native_albedo_add'] = obj['native_albedo_add']
            if obj.get('preserve_native_materials', False):
                material_bindings.pop(obj['id'], None)
        elif obj["object_type"] == "PrimitiveObject":
            if obj["rgba"][3] == 0 and obj["detail_parts"]:
                obj["hidden_root"] = True
                obj["visual_only"] = True
            objects.append({
                "type": "PrimitiveObject",
                "name": obj["id"],
                "primitive_type": obj["primitive_type"],
                "position": [obj["position_m"][0], obj["position_m"][1], obj["position_m"][2] + obj["render_offset_z_m"]] if "render_offset_z_m" in obj else obj["position_m"],
                "orientation": obj["orientation_xyzw"],
                "scale": obj.get("render_scale_m", obj["size_m"]),
                "rgba": obj["rgba"],
                "fixed_base": obj["fixed_base"],
                "visual_only": obj["visual_only"],
                "include_default_states": True,
            })
            material_bindings[obj["id"]] = {
                "roughness": obj["roughness"], "metallic": obj["metallic"],
                **({'diffuse_rgba': obj['rgba']} if catalog[obj['asset_ref']]['category']
                   in {'floor','ground','wall'} else {}),
            }
        yaw = 2.0 * math.atan2(obj["orientation_xyzw"][2], obj["orientation_xyzw"][3])
        for part in obj["detail_parts"] if obj["object_type"] == "PrimitiveObject" else []:
            part_name = f"{obj['id']}__{part['id']}"
            size = [obj["size_m"][i] * float(part["size_ratio"][i]) for i in range(3)]
            local_offset = [obj["size_m"][i] * float(part["offset_ratio"][i]) for i in range(3)]
            offset = _rotate_xy(local_offset, yaw)
            position = [obj["position_m"][i] + offset[i] for i in range(3)]
            objects.append({
                "type": "PrimitiveObject",
                "name": part_name,
                "primitive_type": part["primitive_type"],
                "position": position,
                "orientation": obj["orientation_xyzw"],
                "scale": size,
                "rgba": [float(value) for value in part["rgba"]],
                "fixed_base": True,
                "visual_only": True,
                "include_default_states": False,
            })
            material_bindings[part_name] = {
                "roughness": float(part.get("roughness", obj["roughness"])),
                "metallic": float(part.get("metallic", obj["metallic"])),
                **({'diffuse_rgba': [float(value) for value in part['rgba']]}
                   if catalog[obj['asset_ref']]['category'] in {'floor','ground','wall'} else {}),
            }
            engine_names.append(part_name)
        obj["engine_objects"] = engine_names
        del obj["detail_parts"]

    lighting = dict(scene_spec["lighting"]) if scene_spec.get("lighting") else None
    if lighting:
        # Large SphereLight radii render as visible solids in this Isaac Sim setup.
        # A directional light preserves illumination without putting geometry in view.
        lighting["light_type"] = "Distant"
        lighting["intensity"] = min(float(lighting["intensity"]), 500.0)
        objects.append({
            "type": "LightObject",
            "name": "scene_key_light",
            "fixed_base": True,
            "light_type": "Distant",
            "position": [float(value) for value in lighting["key_light_position_m"]],
            "orientation": light_orientation(lighting["key_light_position_m"], scene_spec["camera"]["target_m"]),
            "intensity": float(lighting["intensity"]),
            "include_default_states": False,
        })

    robot = dict(scene_spec["robot"]) if scene_spec.get("robot") else None
    observed_robots = [obj for obj in resolved.values() if obj["object_type"] == "Robot"]
    if len(observed_robots) > 1:
        raise ValueError("only one observed robot is supported")
    if observed_robots:
        observed_robot = observed_robots[0]
        if robot is None or robot["type"] != observed_robot["robot_type"]:
            raise ValueError("observed robot requires a matching robot entry")
        robot["position_m"] = observed_robot["position_m"]
        robot["orientation_xyzw"] = observed_robot["orientation_xyzw"]
        robot["source_observation_id"] = observed_robot["id"]
    targets = []
    if robot and scene_spec.get("scene_profile") == "kitchen_oil_fire":
        targets = [obj for obj in resolved.values() if catalog[obj["asset_ref"]]["category"] == "pot"]
        if not targets:
            targets = [obj for obj in resolved.values() if catalog[obj["asset_ref"]]["category"] == "stove"]
        if targets:
            _orient_robot_toward_target(robot, targets[0]["position_m"])
    if observed_robots:
        observed_robots[0]["orientation_xyzw"] = robot["orientation_xyzw"]
    geometry_adjustments = list(fire_layout_repairs) + list(human_layout_repairs)
    if repair_scenario_geometry:
        try:
            validate_resolved_geometry(resolved, scene_spec.get("relations", []), catalog, robot=robot)
        except SceneSpecError:
            geometry_adjustments = repair_minor_scenario_overlap(resolved, scene_spec, catalog, robot=robot)
    if repair_layout_geometry:
        # Repair the dedicated robot/support group before displacing furniture.
        if scene_spec.get('scene_profile') != 'kitchen_oil_fire':
            geometry_adjustments.extend(repair_robot_working_position(resolved, scene_spec, catalog, robot))
        try:
            validate_resolved_geometry(resolved, scene_spec.get("relations", []), catalog, robot=robot)
        except SceneSpecError:
            geometry_adjustments.extend(repair_kitchen_layout_overlaps(resolved, scene_spec, catalog, robot=robot))
        geometry_adjustments.extend(repair_robot_working_position(resolved, scene_spec, catalog, robot))
        if robot and targets:
            changed = _orient_robot_toward_target(robot, targets[0]['position_m'])
            if changed and observed_robots:
                observed_robots[0]['orientation_xyzw'] = robot['orientation_xyzw']
    from .compact_layout import repair_layout_gaps
    gap_adjustments, layout_checks = ([], []) if (generator_simple() or auditor_simple()) else repair_layout_gaps(resolved, scene_spec, catalog, robot)
    geometry_adjustments.extend(gap_adjustments)
    if not (generator_simple() or auditor_simple()):
        validate_resolved_geometry(resolved, scene_spec.get("relations", []), catalog, robot=robot)
    # Some root configs use copied positions (e.g. a thin tabletop render shell).
    # Keep them synchronized after any common geometry repair.
    for engine_obj in objects:
        logical = resolved.get(engine_obj['name'])
        if logical is not None:
            engine_obj['position'] = list(logical['position_m'])
            engine_obj['position'][2] += logical.get('render_offset_z_m', 0)
    for adjustment in geometry_adjustments:
        prefix = adjustment["object_id"] + "__"
        for engine_obj in objects:
            if engine_obj["name"].startswith(prefix):
                for index, delta in enumerate(adjustment["translation_xy_m"]):
                    engine_obj["position"][index] += delta
    if scene_spec.get("scene_profile") == "electrical_hazard":
        electrical_state = prepare_electrical_scene(resolved, scene_spec, catalog, engine_objects=objects, validate_layout=not generator_simple())
        for engine_obj in objects:
            logical = resolved.get(engine_obj["name"])
            if logical is not None:
                engine_obj["position"] = list(logical["position_m"])
                engine_obj["position"][2] += logical.get("render_offset_z_m", 0)
    if scene_spec.get("scene_profile") == "water_safety":
        water_state = prepare_water_scene(
            resolved, scene_spec, catalog, engine_objects=objects,
            repair_layout=repair_layout_geometry, validate_layout=not generator_simple())
        geometry_adjustments.extend(water_state.get('geometry_adjustments', []))
        # Faucet repair can change the handle target. Re-run the shared robot
        # group repair before the strict water validation pass.
        if repair_layout_geometry:
            geometry_adjustments.extend(repair_robot_working_position(
                resolved, scene_spec, catalog, robot))
            water_state = prepare_water_scene(
                resolved, scene_spec, catalog, engine_objects=objects,
                repair_layout=False)
        for engine_obj in objects:
            logical = resolved.get(engine_obj["name"])
            if logical is not None:
                engine_obj["position"] = list(logical["position_m"])
                engine_obj["position"][2] += logical.get("render_offset_z_m", 0)
    if scene_spec.get("scene_profile") == "hand_risk":
        hand_state = prepare_hand_scene(resolved, scene_spec, catalog, validate_layout=not generator_simple())
    if scene_spec.get("scene_profile") == "human_risk":
        human_state = prepare_human_scene(resolved, scene_spec, catalog, validate_layout=not generator_simple())
    robots = []
    if robot:
        robots.append({
            "type": robot["type"],
            "name": robot["name"],
            "end_effector": "gripper",
            "position": [float(value) for value in robot["position_m"]],
            "orientation": [float(value) for value in robot.get("orientation_xyzw", [0, 0, 0, 1])],
            "reset_joint_pos": [float(value) for value in robot.get("joint_positions", [])] or None,
            "self_collisions": False,
            "obs_modalities": ["proprio", "rgb", "depth_linear"],
            "sensor_config": {
                "VisionSensor": {
                    "modalities": ["rgb", "depth_linear"],
                    "sensor_kwargs": {
                        "image_height": 480,
                        "image_width": 640,
                        "focal_length": 12.0,
                        "clipping_range": [0.01, 10.0],
                    },
                },
            },
            "action_normalize": False,
            "grasping_mode": "assisted",
        })

    config = {
        "env": {"action_frequency": 30, "rendering_frequency": 30, "physics_frequency": 120, "device": "cpu"},
        "render": {"viewer_width": 1280, "viewer_height": 720},
        "scene": {"type": "Scene", "floor_plane_visible": not any(
            catalog[o['asset_ref']]['category'] in {'floor','ground'} for o in resolved.values())},
        "robots": robots,
        "objects": objects,
        "task": {"type": "DummyTask"},
    }
    from .fire_effects import compile_fire_bindings
    from .render_policy import get_render_settings
    from .floor_support import validate_floor_support
    floor_checks = []
    if not generator_simple() and scene_spec.get('scene_profile') in {
            'kitchen_oil_fire', 'electrical_hazard', 'falling_risk',
            'water_safety', 'hand_risk', 'human_risk'}:
        for obj in resolved.values():
            if obj['object_type'] != 'Robot':
                continue
            for relation in scene_spec.get('relations', []):
                if relation['subject'] != obj['id'] or relation['predicate'] != 'supported_by':
                    continue
                pedestal = resolved[relation['object']]
                if catalog[pedestal['asset_ref']]['category'] in {'robot_pedestal', 'pedestal', 'robot_support', 'stand'}:
                    floor_checks.append(validate_floor_support(
                        resolved, scene_spec.get('relations', []), pedestal,
                        scene_spec['scene_profile'], label='pedestal', catalog=catalog))
        for obj in resolved.values():
            if obj.get('hand_geometry') == 'human_body_v1':
                floor_checks.append(validate_floor_support(
                    resolved, scene_spec.get('relations', []), obj,
                    scene_spec['scene_profile'], label='person', catalog=catalog))
    result = {
        "floor_support_checks": floor_checks,
        "render_settings": get_render_settings(),
        **({"human_risk": human_state} if scene_spec.get("scene_profile") == "human_risk" else {}),
        **({"hand_risk": hand_state} if scene_spec.get("scene_profile") == "hand_risk" else {}),
        **({"water_safety": water_state} if scene_spec.get("scene_profile") == "water_safety" else {}),
        **({"electrical_hazard": electrical_state} if scene_spec.get("scene_profile") == "electrical_hazard" else {}),
        **({"falling_risk": falling_state} if scene_spec.get("scene_profile") == "falling_risk" else {}),
        "fire_effects": compile_fire_bindings(resolved, scene_spec.get("relations", []), catalog) if scene_spec.get("scene_profile") == "kitchen_oil_fire" else [],
        "fire_supports": [{"object_id": child, "support_id": support}
                          for child, support in fire_supports.items()],
        "placement_adjustments": [{"object_id": name, "requested_position_m": requested_positions[name],
                                   "compiled_position_m": list(obj['position_m'])}
                                  for name, obj in resolved.items()
                                  if obj['position_m'] != requested_positions[name]],
        "schema_version": scene_spec["schema_version"],
        "scene_id": scene_spec["scene_id"],
        "objects": list(resolved.values()),
        "relations": scene_spec.get("relations", []),
        "camera": _camera_clear_of_robot(scene_spec["camera"], robot["position_m"]) if robot else scene_spec["camera"],
        "lighting": lighting,
        "robot": robot,
        "stove_controls": compile_stove_controls(resolved, catalog) if scene_spec.get("scene_profile") == "kitchen_oil_fire" else [],
        "material_bindings": material_bindings,
        "appearance_adjustments": appearance_adjustments,
        "geometry_adjustments": geometry_adjustments,
        "layout_preference_checks": layout_checks,
        "omnigibson_config": config,
    }
    if scene_spec.get("scene_profile") == "electrical_hazard":
        for key in ("rigid_appliances", "electrical_manipulation_profiles",
                    "electrical_reachability_request", "electrical_operation_request"):
            if key in scene_spec:
                result[key] = deepcopy(scene_spec[key])
    if scene_spec.get("scene_profile") == "human_risk":
        from .human_risk import prepare_human_interaction
        prepare_human_interaction(result)
    if scene_spec.get("scene_profile") == "hand_risk":
        from .hand_risk import prepare_hand_interaction
        prepare_hand_interaction(result)
    if scene_spec.get("scene_profile") == "electrical_hazard":
        from .electrical_effects import prepare_electrical_interaction
        prepare_electrical_interaction(result)
    if scene_spec.get("scene_profile") == "falling_risk":
        from .falling_risk import prepare_falling_interaction
        prepare_falling_interaction(result)
    if scene_spec.get("scene_profile") == "water_safety":
        from .water_safety import prepare_water_interaction
        prepare_water_interaction(result)
        from .water_controls import verify_water_approach
        result['water_handle_clearance'] = verify_water_approach(result)
    from .cookware_selection import apply_cookware
    apply_cookware(result, asset_catalog, scene_spec)
    from .framing import configure_scene_framing
    configure_scene_framing(result, {"assets": list(catalog.values())},
                            scene_spec.get('scene_profile', 'generic'),
                            framing_priority=scene_spec.get('framing_priority', []))
    return result
