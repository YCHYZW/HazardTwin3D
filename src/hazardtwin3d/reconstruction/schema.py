from hazardtwin3d.visualization.policy import generator_simple, auditor_simple
import math
import re


ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
PRIMITIVE_TYPES = {"Cube", "Cylinder", "Sphere"}
ASSET_TYPES = {"PrimitiveObject", "DatasetObject", "Robot"}
ROBOT_TYPES = {"FrankaPanda"}
FRANKA_JOINT_LIMITS = [(-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973),
                       (-3.0718, -0.0698), (-2.8973, 2.8973), (-0.0175, 3.7525),
                       (-2.8973, 2.8973), (0.0, 0.04), (0.0, 0.04)]
RELATION_TYPES = {"supported_by", "attached_to", "contained_in"}
MOUNTING_TYPES = {"floor", "surface", "wall", "unknown"}
DEPTH_LAYERS = {"foreground", "midground", "background"}


class SceneSpecError(ValueError):
    """Raised when a V1 artifact cannot be safely compiled."""


def _fail(path, message):
    raise SceneSpecError(f"{path}: {message}")


def _mapping(value, path):
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    return value


def _list(value, path):
    if not isinstance(value, list):
        _fail(path, "must be an array")
    return value


def _string(value, path):
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a non-empty string")
    return value


def _identifier(value, path):
    value = _string(value, path)
    if not ID_PATTERN.fullmatch(value):
        _fail(path, "must match ^[A-Za-z][A-Za-z0-9_]*$")
    return value


def _number(value, path, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(path, "must be a finite number")
    if positive and value <= 0:
        _fail(path, "must be greater than zero")
    return float(value)


def _vector(value, path, length, *, positive=False):
    value = _list(value, path)
    if len(value) != length:
        _fail(path, f"must contain {length} numbers")
    return [_number(item, f"{path}[{index}]", positive=positive) for index, item in enumerate(value)]


def validate_observation(value, profile="generic"):
    value = _mapping(value, "observation")
    profile = value.get("scene_profile", profile) if profile == "generic" else profile
    version = value.get("schema_version")
    if version not in {"1.0", "1.1"}:
        _fail("observation.schema_version", "must be '1.0' or '1.1'")
    _string(value.get("scene_id"), "observation.scene_id")
    if version == "1.1":
        scene = _mapping(value.get("scene"), "observation.scene")
        _string(scene.get("type"), "observation.scene.type")
        _string(scene.get("description"), "observation.scene.description")
        if "environment" in value:
            environment = _mapping(value["environment"], "observation.environment")
            _string(environment.get("layout"), "observation.environment.layout")
            for field in ("boundaries", "surfaces", "spatial_zones", "scale_cues", "occlusions"):
                for index, item in enumerate(_list(environment.get(field, []), f"observation.environment.{field}")):
                    _string(item, f"observation.environment.{field}[{index}]")
        camera = _mapping(value.get("camera"), "observation.camera")
        _string(camera.get("viewpoint"), "observation.camera.viewpoint")
        _number(camera.get("estimated_horizontal_fov_deg"), "observation.camera.estimated_horizontal_fov_deg", positive=True)
        lighting = _mapping(value.get("lighting"), "observation.lighting")
        _string(lighting.get("brightness"), "observation.lighting.brightness")
        _string(lighting.get("color_temperature"), "observation.lighting.color_temperature")
    objects = _list(value.get("objects"), "observation.objects")
    object_limit = 24 if profile in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"} or value.get("scene_profile") in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"} else 12
    if 'object_budget' in value:
        object_limit = value['object_budget']
        if type(object_limit) is not int or not 1 <= object_limit <= 128:
            _fail('object_budget', 'must be an integer between 1 and 128')
    if not 1 <= len(objects) <= object_limit:
        _fail("observation.objects", f"V1 requires between 1 and {object_limit} objects")
    ids = set()
    for index, obj in enumerate(objects):
        path = f"observation.objects[{index}]"
        obj = _mapping(obj, path)
        object_id = _identifier(obj.get("id"), f"{path}.id")
        if object_id in ids:
            _fail(f"{path}.id", f"duplicate id '{object_id}'")
        ids.add(object_id)
        _string(obj.get("category"), f"{path}.category")
        _vector(obj.get("bbox_norm_xyxy"), f"{path}.bbox_norm_xyxy", 4)
        x1, y1, x2, y2 = obj["bbox_norm_xyxy"]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            _fail(f"{path}.bbox_norm_xyxy", "must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
        if version == "1.1":
            _string(obj.get("role"), f"{path}.role")
            visible_fraction = _number(obj.get("visible_fraction"), f"{path}.visible_fraction")
            if not 0 <= visible_fraction <= 1:
                _fail(f"{path}.visible_fraction", "must be between 0 and 1")
            if obj.get("depth_layer") not in DEPTH_LAYERS:
                _fail(f"{path}.depth_layer", f"must be one of {sorted(DEPTH_LAYERS)}")
            appearance = _mapping(obj.get("appearance"), f"{path}.appearance")
            rgba = _vector(appearance.get("primary_rgba"), f"{path}.appearance.primary_rgba", 4)
            if any(not 0 <= channel <= 1 for channel in rgba):
                _fail(f"{path}.appearance.primary_rgba", "channels must be between 0 and 1")
            _string(appearance.get("material"), f"{path}.appearance.material")
            _string(appearance.get("finish"), f"{path}.appearance.finish")
            geometry = _mapping(obj.get("geometry"), f"{path}.geometry")
            _string(geometry.get("shape_family"), f"{path}.geometry.shape_family")
            _vector(geometry.get("dimension_ratio_xyz"), f"{path}.geometry.dimension_ratio_xyz", 3, positive=True)
            placement = _mapping(obj.get("placement"), f"{path}.placement")
            if placement.get("mounting") not in MOUNTING_TYPES:
                _fail(f"{path}.placement.mounting", f"must be one of {sorted(MOUNTING_TYPES)}")
            center = _vector(placement.get("image_center_norm"), f"{path}.placement.image_center_norm", 2)
            if any(not 0 <= coordinate <= 1 for coordinate in center):
                _fail(f"{path}.placement.image_center_norm", "coordinates must be between 0 and 1")
            confidence = _number(obj.get("confidence"), f"{path}.confidence")
            if not 0 <= confidence <= 1:
                _fail(f"{path}.confidence", "must be between 0 and 1")
            _string(obj.get("evidence"), f"{path}.evidence")
    for index, relation in enumerate(_list(value.get("relations", []), "observation.relations")):
        path = f"observation.relations[{index}]"
        relation = _mapping(relation, path)
        subject = _identifier(relation.get("subject"), f"{path}.subject")
        target = _identifier(relation.get("object"), f"{path}.object")
        if subject not in ids or target not in ids:
            _fail(path, "references an unknown object")
        if relation.get("predicate") not in RELATION_TYPES:
            _fail(f"{path}.predicate", f"must be one of {sorted(RELATION_TYPES)}")
    return value


def validate_asset_catalog(value):
    value = _mapping(value, "asset_catalog")
    assets = _list(value.get("assets"), "asset_catalog.assets")
    catalog = {}
    for index, asset in enumerate(assets):
        path = f"asset_catalog.assets[{index}]"
        asset = _mapping(asset, path)
        asset_id = _identifier(asset.get("id"), f"{path}.id")
        if asset_id in catalog:
            _fail(f"{path}.id", f"duplicate id '{asset_id}'")
        object_type = asset.get("object_type", "PrimitiveObject")
        if object_type not in ASSET_TYPES:
            _fail(f"{path}.object_type", f"must be one of {sorted(ASSET_TYPES)}")
        if object_type == "PrimitiveObject":
            primitive = asset.get("primitive_type")
            if primitive not in PRIMITIVE_TYPES:
                _fail(f"{path}.primitive_type", f"must be one of {sorted(PRIMITIVE_TYPES)}")
        elif object_type == "DatasetObject":
            _identifier(asset.get("dataset_category"), f"{path}.dataset_category")
            _identifier(asset.get("dataset_model"), f"{path}.dataset_model")
        else:
            if asset.get("robot_type") not in ROBOT_TYPES:
                _fail(f"{path}.robot_type", f"must be one of {sorted(ROBOT_TYPES)}")
        _vector(asset.get("default_size_m"), f"{path}.default_size_m", 3, positive=True)
        if 'external_asset' in asset:
            binding = _mapping(asset['external_asset'], f'{path}.external_asset')
            if binding.get('source') not in {'HazardArena', 'LocalMesh'}:
                _fail(f'{path}.external_asset.source', 'must be HazardArena or LocalMesh')
            for key in ('usd_path','metadata_path'):
                _string(binding.get(key), f'{path}.external_asset.{key}')
            _vector(binding.get('native_size_m'), f'{path}.external_asset.native_size_m', 3, positive=True)
        if "support_surface_offset_z_ratio" in asset:
            _number(asset["support_surface_offset_z_ratio"], f"{path}.support_surface_offset_z_ratio")
        _vector(asset.get("rgba"), f"{path}.rgba", 4)
        if any(not 0 <= channel <= 1 for channel in asset["rgba"]):
            _fail(f"{path}.rgba", "channels must be between 0 and 1")
        categories = _list(asset.get("compatible_categories", [asset.get("category")]), f"{path}.compatible_categories")
        for category_index, category in enumerate(categories):
            _string(category, f"{path}.compatible_categories[{category_index}]")
        for part_index, part in enumerate(_list(asset.get("detail_parts", []), f"{path}.detail_parts")):
            part_path = f"{path}.detail_parts[{part_index}]"
            part = _mapping(part, part_path)
            _identifier(part.get("id"), f"{part_path}.id")
            if part.get("primitive_type") not in PRIMITIVE_TYPES:
                _fail(f"{part_path}.primitive_type", f"must be one of {sorted(PRIMITIVE_TYPES)}")
            _vector(part.get("size_ratio"), f"{part_path}.size_ratio", 3, positive=True)
            _vector(part.get("offset_ratio"), f"{part_path}.offset_ratio", 3)
            rgba = _vector(part.get("rgba"), f"{part_path}.rgba", 4)
            if any(not 0 <= channel <= 1 for channel in rgba):
                _fail(f"{part_path}.rgba", "channels must be between 0 and 1")
        catalog[asset_id] = asset
    return catalog


def effective_asset_catalog(base_catalog, scene_spec):
    """Merge bounded, declarative assets authored for one scene."""
    base = validate_asset_catalog(base_catalog)
    custom = _list(scene_spec.get("custom_assets", []), "scene_spec.custom_assets")
    asset_budget = scene_spec.get("custom_asset_budget", 8)
    if type(asset_budget) is not int or not 1 <= asset_budget <= 32:
        _fail("scene_spec.custom_asset_budget", "must be an integer between 1 and 32")
    if len(custom) > asset_budget:
        _fail("scene_spec.custom_assets", f"may contain at most {asset_budget} authored assets")
    for index, asset in enumerate(custom):
        path = f"scene_spec.custom_assets[{index}]"
        asset = _mapping(asset, path)
        asset_id = _identifier(asset.get("id"), f"{path}.id")
        if asset_id in base:
            _fail(f"{path}.id", "must not replace a supplied asset")
        if asset.get("object_type") != "PrimitiveObject":
            _fail(f"{path}.object_type", "authored assets must be PrimitiveObject")
        _string(asset.get("authoring_reason"), f"{path}.authoring_reason")
        parts = _list(asset.get("detail_parts", []), f"{path}.detail_parts")
        if len(parts) > 24:
            _fail(f"{path}.detail_parts", "may contain at most 24 parts")
        allowed = {
            "id", "category", "compatible_categories", "object_type", "primitive_type",
            "default_size_m", "rgba", "roughness", "metallic", "fixed_base",
            "visual_only", "detail_parts", "authoring_reason", "support_surface_offset_z_ratio",
        }
        unknown = set(asset) - allowed
        if unknown:
            _fail(path, f"unsupported fields: {sorted(unknown)}")
        if asset.get("primitive_type") not in PRIMITIVE_TYPES:
            _fail(f"{path}.primitive_type", f"must be one of {sorted(PRIMITIVE_TYPES)}")
        category = _string(asset.get('category'), f'{path}.category').strip().lower().replace(' ', '_')
        from .appliance_assets import is_appliance_category
        if is_appliance_category(category) and not (generator_simple() or auditor_simple()):
            _fail(path, 'procedural appliances are forbidden; select a prebuilt appliance substitution')
        categories = {category, *[str(c).strip().lower().replace(' ', '_')
                                for c in asset.get('compatible_categories', [])]}
        existing = [candidate['id'] for candidate in base.values()
                    if categories & {str(c).strip().lower().replace(' ', '_') for c in
                                    [candidate.get('category', ''), *candidate.get('compatible_categories', [])]}]
        if existing and not (generator_simple() or auditor_simple()) and category not in {'robot_pedestal', 'pedestal', 'robot_support'}:
            _fail(path, f"must reuse an existing asset for category '{category}': {existing}; "
                  'custom assets are allowed only when no compatible asset exists')
        size = _vector(asset.get("default_size_m"), f"{path}.default_size_m", 3, positive=True)
        if ('chair' in str(asset.get('category', '')) and parts and size[2] > .45
                and asset.get('primitive_type') in {'Cube','Cylinder'}
                and _vector(asset.get('rgba'), f'{path}.rgba', 4)[3] > 0):
            _fail(f'{path}.rgba', 'Compound chair parent must be transparent (alpha=0); '
                  'reuse a native chair or build visible seat/back/legs as detail_parts, '
                  'rather than an opaque full-chair bounding cylinder/cube')
        if any(value > 10 for value in size):
            _fail(f"{path}.default_size_m", "each dimension must be at most 10 m")
        for field in ("roughness", "metallic"):
            if field in asset and not 0 <= _number(asset[field], f"{path}.{field}") <= 1:
                _fail(f"{path}.{field}", "must be between 0 and 1")
        part_ids = set()
        for part_index, part in enumerate(parts):
            part_path = f"{path}.detail_parts[{part_index}]"
            part = _mapping(part, part_path)
            part_id = _identifier(part.get("id"), f"{part_path}.id")
            if part_id in part_ids:
                _fail(f"{part_path}.id", "duplicate part id")
            part_ids.add(part_id)
            unknown_part = set(part) - {
                "id", "primitive_type", "size_ratio", "offset_ratio", "rgba", "roughness", "metallic"
            }
            if unknown_part:
                _fail(part_path, f"unsupported fields: {sorted(unknown_part)}")
            if any(number > 2 for number in _vector(part.get("size_ratio"), f"{part_path}.size_ratio", 3, positive=True)):
                _fail(f"{part_path}.size_ratio", "each ratio must be at most 2")
            if any(abs(number) > 2 for number in _vector(part.get("offset_ratio"), f"{part_path}.offset_ratio", 3)):
                _fail(f"{part_path}.offset_ratio", "each offset ratio must be within -2 and 2")
            for field in ("roughness", "metallic"):
                if field in part and not 0 <= _number(part[field], f"{part_path}.{field}") <= 1:
                    _fail(f"{part_path}.{field}", "must be between 0 and 1")
    merged = {"schema_version": base_catalog.get("schema_version", "1.1"),
              "assets": [*base_catalog["assets"], *custom]}
    return merged, validate_asset_catalog(merged)


def _asset_categories(asset):
    return {str(category).strip().lower().replace(' ', '_') for category in
            [asset.get('category', ''), *asset.get('compatible_categories', [])]}


def _mesh_asset(asset):
    return (asset.get('object_type') == 'DatasetObject'
            or asset.get('external_asset', {}).get('source') in {'HazardArena', 'LocalMesh'}
            or asset.get('human_asset', {}).get('source') == 'SynBody')


def _require_existing_mesh(asset, category, catalog, profile, path):
    """Enforce mesh preference even when compilation has no observation."""
    if generator_simple() or auditor_simple():
        return
    category = category.strip().lower().replace(' ', '_')
    from .appliance_assets import is_appliance_category
    if is_appliance_category(category) and (not _mesh_asset(asset) or
            (asset.get('object_type') == 'DatasetObject' and not is_appliance_category(asset.get('dataset_category')))):
        _fail(path, f"procedural appliances are forbidden for '{category}'; use an existing native appliance, "
              'or another prebuilt electrical appliance when the exact subtype is unavailable')
    from .asset_retrieval import GROUP_ASSET_QUERIES
    components = set(GROUP_ASSET_QUERIES.get(category, ()))
    component_assets = [candidate['id'] for candidate in catalog.values()
                        if _mesh_asset(candidate) and components & _asset_categories(candidate)]
    if component_assets and not _mesh_asset(asset) and asset.get('detail_parts'):
        _fail(path, f"decompose '{category}' into installed component meshes instead of primitive parts; "
              f"available component asset IDs: {component_assets}")
    alternatives = [candidate['id'] for candidate in catalog.values()
                    if _mesh_asset(candidate) and category in _asset_categories(candidate)]
    structural = category in {'floor', 'ground', 'wall', 'ceiling', 'countertop',
                              'worktop', 'counter', 'pedestal', 'robot_pedestal', 'robot_support'}
    water_control = profile == 'water_safety' and (
        asset.get('water_control_geometry') == 'gooseneck_v1'
        or (asset.get('category') == 'sink' and asset.get('id') == 'electrical_sink'))
    calibrated_knife = profile in {'hand_risk', 'human_risk'} and asset.get('hand_geometry') == 'knife_edge_v1'
    if alternatives and not _mesh_asset(asset) and not structural and not water_control and not calibrated_knife:
        _fail(path, f"must use a native DatasetObject or converted mesh for category '{category}'; "
              f"compatible mesh asset IDs: {alternatives}")


def validate_scene_spec(value, asset_catalog, observation=None, profile="generic"):
    value = _mapping(value, "scene_spec")
    version = value.get("schema_version")
    if version not in {"1.0", "1.1"}:
        _fail("scene_spec.schema_version", "must be '1.0' or '1.1'")
    _identifier(value.get("scene_id"), "scene_spec.scene_id")
    if value.get("length_unit") != "m":
        _fail("scene_spec.length_unit", "must be 'm'")
    if value.get("world_up") != "Z":
        _fail("scene_spec.world_up", "must be 'Z'")
    if "custom_assets" in value:
        # Also validate direct calls that receive an already merged catalog.
        for index, asset in enumerate(_list(value["custom_assets"], "scene_spec.custom_assets")):
            asset_id = _identifier(_mapping(asset, f"scene_spec.custom_assets[{index}]").get("id"),
                                   f"scene_spec.custom_assets[{index}].id")
            if asset_id not in asset_catalog:
                _fail(f"scene_spec.custom_assets[{index}].id", "must be included in the effective asset catalog")

    objects = _list(value.get("objects"), "scene_spec.objects")
    object_limit = 24 if profile in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"} or value.get("scene_profile") in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"} else 12
    if 'object_budget' in value:
        object_limit = value['object_budget']
        if type(object_limit) is not int or not 1 <= object_limit <= 128:
            _fail('object_budget', 'must be an integer between 1 and 128')
    if not 1 <= len(objects) <= object_limit:
        _fail("scene_spec.objects", f"V1 requires between 1 and {object_limit} objects")
    ids = set()
    custom_ids = {asset['id'] for asset in value.get('custom_assets', [])}
    for index, obj in enumerate(objects):
        path = f"scene_spec.objects[{index}]"
        obj = _mapping(obj, path)
        object_id = _identifier(obj.get("id"), f"{path}.id")
        if object_id in ids:
            _fail(f"{path}.id", f"duplicate id '{object_id}'")
        ids.add(object_id)
        if obj.get("asset_ref") not in asset_catalog:
            _fail(f"{path}.asset_ref", "must reference the supplied asset catalog")
        from .asset_compatibility import dataset_import_issue
        import_issue=dataset_import_issue(asset_catalog[obj['asset_ref']])
        if import_issue:
            _fail(f'{path}.asset_ref',import_issue)
        selected_asset = asset_catalog[obj['asset_ref']]
        from .appliance_assets import appliance_requirement
        requirement = appliance_requirement(obj, selected_asset, value.get('scene_profile', profile))
        if requirement:
            _require_existing_mesh(selected_asset, requirement, asset_catalog,
                                   value.get('scene_profile', profile), f'{path}.asset_ref')
        _require_existing_mesh(selected_asset, selected_asset['category'], asset_catalog,
                               profile, f'{path}.asset_ref')
        _vector(obj.get("position_m"), f"{path}.position_m", 3)
        if "size_m" in obj:
            _vector(obj["size_m"], f"{path}.size_m", 3, positive=True)
        if "yaw_deg" in obj:
            _number(obj["yaw_deg"], f"{path}.yaw_deg")
        if "orientation_xyzw" in obj:
            quaternion = _vector(obj["orientation_xyzw"], f"{path}.orientation_xyzw", 4)
            if abs(sum(v*v for v in quaternion) - 1.0) > 1e-5:
                _fail(f"{path}.orientation_xyzw", "must be a normalized quaternion")
        appearance = _mapping(obj.get("appearance", {}), f"{path}.appearance")
        if 'native_albedo_add' in appearance:
            lift = _number(appearance['native_albedo_add'], f'{path}.appearance.native_albedo_add')
            if not 0 <= lift <= .3:
                _fail(f'{path}.appearance.native_albedo_add', 'must be between 0 and 0.3')
        if 'preserve_native_diffuse' in appearance and type(appearance['preserve_native_diffuse']) is not bool:
            _fail(f'{path}.appearance.preserve_native_diffuse', 'must be a boolean')
        if 'preserve_native_materials' in appearance and type(appearance['preserve_native_materials']) is not bool:
            _fail(f'{path}.appearance.preserve_native_materials', 'must be a boolean')
        if version == "1.1":
            source_id = object_id if generator_simple() else _identifier(obj.get("source_observation_id"), f"{path}.source_observation_id")
            if source_id != object_id:
                _fail(f"{path}.source_observation_id", "must equal the object id in V1.1")
            rgba = _vector(appearance.get("rgba", asset_catalog[obj['asset_ref']]['rgba']), f"{path}.appearance.rgba", 4)
            if any(not 0 <= channel <= 1 for channel in rgba):
                _fail(f"{path}.appearance.rgba", "channels must be between 0 and 1")
            if 'knife_handle_rgba' in appearance:
                handle = _vector(appearance['knife_handle_rgba'], f'{path}.appearance.knife_handle_rgba', 4)
                if any(not 0 <= channel <= 1 for channel in handle):
                    _fail(f'{path}.appearance.knife_handle_rgba', 'channels must be between 0 and 1')
            for field in ("roughness", "metallic"):
                default = asset_catalog[obj['asset_ref']].get(field, 0.55 if field == 'roughness' else 0.0)
                number = _number(appearance.get(field, default), f"{path}.appearance.{field}")
                if not 0 <= number <= 1:
                    _fail(f"{path}.appearance.{field}", "must be between 0 and 1")

    from .compact_layout import validate_layout_preferences
    try:
        validate_layout_preferences(value)
    except ValueError as error:
        _fail("scene_spec.layout_preferences", str(error))

    relations = _list(value.get("relations", []), "scene_spec.relations")
    edges = {}
    for index, relation in enumerate(relations):
        path = f"scene_spec.relations[{index}]"
        relation = _mapping(relation, path)
        subject = _identifier(relation.get("subject"), f"{path}.subject")
        target = _identifier(relation.get("object"), f"{path}.object")
        if subject not in ids or target not in ids:
            _fail(path, "references an unknown object")
        if subject == target:
            _fail(path, "an object cannot support itself")
        predicate = relation.get("predicate")
        if predicate not in RELATION_TYPES:
            _fail(f"{path}.predicate", f"must be one of {sorted(RELATION_TYPES)}")
        if predicate == "supported_by" and subject in edges:
            _fail(path, f"'{subject}' has more than one support parent")
        if predicate == "supported_by":
            edges[subject] = target

    for start in edges:
        seen = set()
        node = start
        while node in edges:
            if node in seen:
                _fail("scene_spec.relations", "support graph contains a cycle")
            seen.add(node)
            node = edges[node]

    camera = _mapping(value.get("camera"), "scene_spec.camera")
    _vector(camera.get("position_m"), "scene_spec.camera.position_m", 3)
    _vector(camera.get("target_m"), "scene_spec.camera.target_m", 3)
    if camera["position_m"] == camera["target_m"]:
        _fail("scene_spec.camera", "position and target must differ")
    _number(camera.get("focal_length_mm", 18.0), "scene_spec.camera.focal_length_mm", positive=True)
    if version == "1.1":
        if value.get("robot") is None:
            _fail("scene_spec.robot", "every generated scene requires exactly one FrankaPanda, even when no arm is visible in the reference")
        robot = _mapping(value["robot"], "scene_spec.robot")
        robot_objects = [obj for obj in objects if asset_catalog[obj["asset_ref"]].get("object_type") == "Robot"]
        if len(robot_objects) > 1:
            _fail("scene_spec.objects", "must describe exactly one physical robot; do not duplicate the required FrankaPanda")
        if robot_objects and asset_catalog[robot_objects[0]["asset_ref"]]["robot_type"] != robot.get("type"):
            _fail("scene_spec.robot", "must match the logical Robot asset; both describe the same physical arm")
        lighting = _mapping(value.get("lighting"), "scene_spec.lighting")
        _vector(lighting.get("key_light_position_m"), "scene_spec.lighting.key_light_position_m", 3)
        intensity = _number(lighting.get("intensity"), "scene_spec.lighting.intensity", positive=True)
        if not 50 <= intensity <= 2000:
            _fail("scene_spec.lighting.intensity", "must be between 50 and 2000")
        if lighting.get("light_type", "Distant") not in {"Distant", "Sphere"}:
            _fail("scene_spec.lighting.light_type", "must be Distant or legacy Sphere")
        supported_lighting = {'key_light_position_m', 'intensity', 'light_type', 'radius',
                              'skybox_intensity', 'exposure'}
        if set(lighting) - supported_lighting:
            _fail('scene_spec.lighting', f'unsupported fields: {sorted(set(lighting) - supported_lighting)}')
        for field, low, high in (('skybox_intensity', 0, 2000), ('exposure', -10, 10)):
            if field in lighting:
                amount = _number(lighting[field], f'scene_spec.lighting.{field}')
                if not low <= amount <= high:
                    _fail(f'scene_spec.lighting.{field}', f'must be between {low} and {high}')
        if "radius" in lighting:
            radius = _number(lighting["radius"], "scene_spec.lighting.radius", positive=True)
            if not 0.1 <= radius <= 5:
                _fail("scene_spec.lighting.radius", "must be between 0.1 and 5")

        if value.get("robot") is not None:
            robot = _mapping(value.get("robot"), "scene_spec.robot")
            if robot.get("type") not in ROBOT_TYPES:
                _fail("scene_spec.robot.type", f"must be one of {sorted(ROBOT_TYPES)}")
            _identifier(robot.get("name"), "scene_spec.robot.name")
            _vector(robot.get("position_m"), "scene_spec.robot.position_m", 3)
            _vector(robot.get("orientation_xyzw", [0, 0, 0, 1]), "scene_spec.robot.orientation_xyzw", 4)
            joints = _list(robot.get("joint_positions", []), "scene_spec.robot.joint_positions")
            if joints and len(joints) != 9:
                _fail("scene_spec.robot.joint_positions", "FrankaPanda requires 9 joint positions")
            for index, joint in enumerate(joints):
                path = f"scene_spec.robot.joint_positions[{index}]"
                _number(joint, path)
                lower, upper = FRANKA_JOINT_LIMITS[index]
                if not lower <= joint <= upper:
                    _fail(path, f"must lie within Franka joint limits [{lower}, {upper}]")

    if observation is not None and version == "1.1":
        validate_observation(observation, profile=profile)
        observed = {obj["id"]: obj for obj in observation["objects"]}
        missing = set(observed) - ids
        extras = ids - set(observed)
        if missing:
            _fail("scene_spec.objects", "must reconstruct every observed object exactly once")
        if extras and profile not in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"}:
            _fail("scene_spec.objects", "must reconstruct every observed object exactly once")
        for obj in objects:
            if obj["id"] in extras and (
                not obj["id"].startswith("scenario_") or obj.get("source_kind") != "scenario"
            ):
                _fail("scene_spec.objects", "scenario additions need scenario_ ids and source_kind=scenario")
        observed_relations = {
            (relation["subject"], relation["predicate"], relation["object"])
            for relation in observation.get("relations", [])
        }
        from .scene_graph import relation_assumptions
        inferred_relations = relation_assumptions(value)
        relation_keys = {(r["subject"], r["predicate"], r["object"]) for r in relations}
        if not inferred_relations.issubset(relation_keys):
            _fail("scene_spec.relation_assumptions", "must describe existing physical relations")
        unsupported_relations = []
        for index, relation in enumerate(relations):
            relation_key = (relation["subject"], relation["predicate"], relation["object"])
            involves_scenario_object = relation["subject"] in extras or relation["object"] in extras
            categories = {obj["id"]: asset_catalog[obj["asset_ref"]]["category"] for obj in objects}
            scenario_relation = profile == "kitchen_oil_fire" and (
                involves_scenario_object
                or (relation["predicate"] == "contained_in"
                    and categories[relation["subject"]] == "cooking_oil"
                    and categories[relation["object"]] == "pot")
                or (relation["predicate"] == "supported_by"
                    and categories[relation["subject"]] == "pot"
                    and categories[relation["object"]] == "stove")
            )
            if profile in {"electrical_hazard", "water_safety"}:
                scenario_relation = involves_scenario_object or (
                    relation["predicate"] == "contained_in"
                    and categories[relation["subject"]] == "water"
                    and categories[relation["object"]] == "sink")
            if profile in {"falling_risk", "hand_risk", "human_risk"}:
                scenario_relation = involves_scenario_object
            if relation_key not in observed_relations and relation_key not in inferred_relations and not scenario_relation:
                unsupported_relations.append(f"[{index}] {relation_key}")
        if unsupported_relations:
            _fail("scene_spec.relations", "not supported by the VLM observation; remove ALL unsupported relations: "
                  + "; ".join(unsupported_relations))
        for index, obj in enumerate(objects):
            asset = asset_catalog[obj["asset_ref"]]
            observed_category = (asset['category'] if obj['id'] in extras else
                                 observed[obj['id']]['category']).strip().lower().replace(' ', '_')
            compatible = {category.strip().lower().replace(" ", "_") for category in asset.get(
                "compatible_categories", [asset.get("category", "")]
            )}
            exact_assets_exist = any(
                observed_category in {
                    category.strip().lower().replace(" ", "_")
                    for category in candidate.get("compatible_categories", [candidate.get("category", "")])
                }
                for candidate in asset_catalog.values()
            )
            if exact_assets_exist and observed_category not in compatible:
                _fail(
                    f"scene_spec.objects[{index}].asset_ref",
                    f"must use an asset compatible with observed category '{observed_category}'",
                )
            if obj['asset_ref'] in custom_ids:
                existing_ids = [candidate['id'] for candidate in asset_catalog.values()
                                if candidate['id'] not in custom_ids and observed_category in {
                                    str(c).strip().lower().replace(' ', '_') for c in
                                    [candidate.get('category', ''), *candidate.get('compatible_categories', [])]}]
                if existing_ids:
                    _fail(f'scene_spec.objects[{index}].asset_ref',
                          f'must reuse an existing asset for observed category {observed_category!r}: {existing_ids}')
            _require_existing_mesh(asset, observed_category, asset_catalog, profile,
                                   f'scene_spec.objects[{index}].asset_ref')
            if asset.get("object_type") == "Robot" and (
                value.get("robot") is None or value["robot"]["type"] != asset["robot_type"]
            ):
                _fail(f"scene_spec.objects[{index}].asset_ref", "robot asset requires a matching robot entry")
    return value
