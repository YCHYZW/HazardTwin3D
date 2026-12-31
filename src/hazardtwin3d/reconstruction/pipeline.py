from hazardtwin3d.visualization.policy import generator_simple, auditor_simple
import hashlib
import re
import shlex
import shutil
from pathlib import Path

from .compiler import compile_scene
from .io import copy_reference_image, load_asset_catalog, load_json, write_json
from .model_client import image_data_url
from .prompts import PROMPT_VERSION, SCENE_PROFILES, observation_messages, planning_messages, planning_repair_messages
from .schema import effective_asset_catalog, validate_asset_catalog, validate_observation, validate_scene_spec


def normalize_scenario_additions(spec, observation, profile):
    """Label planner-added kitchen objects without changing observed identities."""
    if profile not in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"} or spec.get("schema_version") != "1.1":
        return []
    if generator_simple():
        return []
    observed_ids = {obj["id"] for obj in observation["objects"]}
    used_ids = {obj["id"] for obj in spec.get("objects", [])}
    changes = []
    for obj in spec.get("objects", []):
        original_id = obj["id"]
        if original_id in observed_ids:
            continue
        candidate = original_id if original_id.startswith("scenario_") else f"scenario_{original_id}"
        suffix = 2
        while candidate != original_id and candidate in used_ids:
            candidate = f"scenario_{original_id}_{suffix}"
            suffix += 1
        if candidate != original_id:
            used_ids.remove(original_id)
            used_ids.add(candidate)
            obj["id"] = candidate
            for relation in spec.get("relations", []) + spec.get("relation_assumptions", []):
                for field in ("subject", "object"):
                    if relation[field] == original_id:
                        relation[field] = candidate
            for other in spec.get("objects", []):
                if other.get("relative_pose", {}).get("parent") == original_id:
                    other["relative_pose"]["parent"] = candidate
            if original_id in spec.get("framing_priority", []):
                spec["framing_priority"] = [candidate if item == original_id else item for item in spec["framing_priority"]]
        obj["source_observation_id"] = candidate
        obj["source_kind"] = "scenario"
        changes.append({"original_id": original_id, "scenario_id": candidate})
    if changes:
        assumptions = spec.setdefault("assumptions", [])
        for item in changes:
            message = f"{item['scenario_id']} is a scenario addition absent from the visual observation."
            if message not in assumptions:
                assumptions.append(message)
    return changes


def normalize_support_assumptions(spec, observation, catalog, profile):
    """Label undeclared planner supports as hypotheses, never observation facts."""
    if profile not in SCENE_PROFILES[1:] or spec.get('schema_version') != '1.1':
        return []
    from .scene_graph import relation_assumptions
    declared = relation_assumptions(spec)
    observed = {(r['subject'], r['predicate'], r['object'])
                for r in observation.get('relations', [])}
    objects = {o['id']: o for o in spec.get('objects', [])}
    support_categories = {'floor', 'ground', 'counter', 'countertop', 'table',
                          'cabinet', 'lower_cabinet', 'shelf', 'pedestal', 'robot_pedestal'}
    repairs = []
    for relation in spec.get('relations', []):
        key = (relation['subject'], relation['predicate'], relation['object'])
        if key in observed or key in declared or relation['predicate'] != 'supported_by':
            continue
        child, parent = objects.get(key[0]), objects.get(key[2])
        if child is None or parent is None or child is parent:
            continue
        child_category = catalog.get(child.get('asset_ref'), {}).get('category')
        parent_category = catalog.get(parent.get('asset_ref'), {}).get('category')
        if parent_category not in support_categories or child_category in {
                None, 'floor', 'ground', 'wall', 'ceiling'}:
            continue
        # An observed different support must be repaired explicitly by the model.
        if any(s == key[0] and p == 'supported_by' and o != key[2]
               for s, p, o in observed):
            continue
        reason = ('Framework-recorded planner support hypothesis; absent from the '
                  'visual observation. Geometry, contact and task validity remain '
                  'subject to compilation and runtime checks.')
        spec.setdefault('relation_assumptions', []).append({**relation, 'reason': reason})
        declared.add(key)
        repairs.append({'type': 'support_relation_assumption', **relation, 'reason': reason})
    return repairs


def normalize_spec_aliases(spec):
    """Translate known model aliases without discarding unsupported settings."""
    changes = []
    lighting = spec.get('lighting')
    if isinstance(lighting, dict) and 'environment_intensity' in lighting:
        value = lighting['environment_intensity']
        if value is not None:
            if 'skybox_intensity' in lighting and lighting['skybox_intensity'] != value:
                raise ValueError('Conflicting environment_intensity and skybox_intensity')
            lighting['skybox_intensity'] = value
        del lighting['environment_intensity']
        changes.append({'type': 'lighting_alias', 'field': 'environment_intensity',
                        'replacement': 'skybox_intensity', 'value': value})
    for asset in spec.get('custom_assets', []):
        if not isinstance(asset, dict) or 'collision_enabled' not in asset:
            continue
        enabled = asset['collision_enabled']
        if type(enabled) is not bool:
            raise ValueError('custom asset collision_enabled must be boolean')
        if 'visual_only' in asset and asset['visual_only'] != (not enabled):
            raise ValueError('Conflicting collision_enabled and visual_only')
        asset['visual_only'] = not enabled
        del asset['collision_enabled']
        changes.append({'type': 'collision_alias', 'asset_id': asset.get('id'),
                        'visual_only': not enabled})
    return changes


def compile_candidate(spec, observation, asset_catalog, profile, scene_validator=None):
    """Shared deterministic compilation for image generators and legacy planners."""
    if auditor_simple():
        import copy
        normalize_spec_aliases(spec)
        preview_spec = copy.deepcopy(spec)
        preview_spec['scene_profile'] = 'generic'
        # Build authored objects without hazard-specific capability requirements.
        resolved = compile_scene(preview_spec, asset_catalog)
        resolved['ablation_preview'] = True
        resolved['scene_profile'] = profile
        effective, _ = effective_asset_catalog(asset_catalog, spec)
        resolved['framework_repairs'] = []
        return resolved, effective
    if generator_simple():
        normalize_spec_aliases(spec)
        effective, catalog_by_id = effective_asset_catalog(asset_catalog, spec)
        validate_scene_spec(spec, catalog_by_id)
        resolved = compile_scene(spec, asset_catalog)
        resolved['framework_repairs'] = []
        return resolved, effective
    alias_repairs = normalize_spec_aliases(spec)
    from .cookware_selection import bind_cookware
    bind_cookware(spec, asset_catalog)
    # Search observed and added categories before enforcing mesh preference.
    from .asset_retrieval import retrieve_assets, scene_asset_queries
    asset_catalog, _ = retrieve_assets(asset_catalog,
        queries=scene_asset_queries(asset_catalog, spec, observation), profile=profile)
    effective_catalog, catalog_by_id = effective_asset_catalog(asset_catalog, spec)
    for obj in spec.get('objects', []):
        if obj.get('asset_ref') not in catalog_by_id:
            raise ValueError(f"Unknown asset_ref {obj.get('asset_ref')!r} for {obj.get('id')}; select an exact ID from the supplied catalog")
    from .robot_support import bind_robot_pedestal
    pedestal_repairs = bind_robot_pedestal(spec, catalog_by_id, profile)
    if pedestal_repairs:
        effective_catalog, catalog_by_id = effective_asset_catalog(asset_catalog, spec)
    from .scene_graph import prepare_graph, synchronize_spec
    repairs = alias_repairs + pedestal_repairs
    observed = {obj['id']: obj for obj in observation.get('objects', [])}
    for obj in spec.get('objects', []):
        appearance = obj.setdefault('appearance', {})
        asset = catalog_by_id.get(obj.get('asset_ref'))
        if not isinstance(appearance, dict) or asset is None:
            continue
        inherited = {}
        if 'rgba' not in appearance:
            observed_appearance = observed.get(obj['id'], {}).get('appearance', {})
            appearance['rgba'] = list(observed_appearance.get('primary_rgba', asset['rgba']))
            inherited['rgba'] = appearance['rgba']
        for field, fallback in (('roughness', 0.55), ('metallic', 0.0)):
            if field not in appearance:
                appearance[field] = asset.get(field, fallback)
                inherited[field] = appearance[field]
        if inherited:
            repairs.append({'type': 'material_defaults', 'object_id': obj['id'],
                            'asset_ref': obj['asset_ref'], 'inherited': inherited})
    repairs.extend(normalize_support_assumptions(spec, observation, catalog_by_id, profile))
    graph_repairs = prepare_graph(spec, catalog_by_id)
    repairs.extend(graph_repairs)
    for repair in graph_repairs:
        if repair.get('type') == 'support_anchor':
            spec.setdefault('assumptions', []).append(
                f"Deterministic support anchor placed {repair['object_id']} on "
                f"{repair['parent']} at the nearest legal contact point "
                f"(XY shift {repair['shift_m']:.3f} m); model coordinates were not used as contact truth."
            )
    validate_scene_spec(spec, catalog_by_id, observation=observation, profile=profile)
    if spec["scene_id"] != observation["scene_id"]:
        raise ValueError(
            f"planner changed scene_id from '{observation['scene_id']}' to '{spec['scene_id']}'"
        )
    resolved = compile_scene(
        spec, asset_catalog, repair_scenario_geometry=True,
        repair_layout_geometry=profile in {"kitchen_oil_fire", "electrical_hazard", "falling_risk", "water_safety", "hand_risk", "human_risk"},
    )
    if scene_validator:
        scene_validator(spec, resolved, catalog_by_id)
    for adjustment in resolved["geometry_adjustments"]:
        object_id = adjustment["object_id"]
        position = next(obj for obj in resolved["objects"] if obj["id"] == object_id)["position_m"]
        next(obj for obj in spec["objects"] if obj["id"] == object_id)["position_m"] = position
        spec.setdefault("assumptions", []).append(
            f"Geometry repair ({adjustment.get('type', 'overlap')}) moved object {object_id} by "
            f"{adjustment['translation_xy_m']} m in XY to improve physical layout."
        )
    synchronize_spec(spec, resolved)
    from .framing import configure_scene_framing
    configure_scene_framing(resolved, effective_catalog, profile, observation,
                            spec.get('framing_priority', []))
    resolved["framework_repairs"] = repairs + resolved["geometry_adjustments"]
    return resolved, effective_catalog


class SceneReconstructionV1:
    def __init__(self, vision_client, planner_client, asset_catalog, scene_profile="generic", scene_validator=None):
        if scene_profile not in SCENE_PROFILES:
            raise ValueError(f"scene_profile must be one of {SCENE_PROFILES}")
        self.vision_client = vision_client
        self.planner_client = planner_client
        from .asset_retrieval import retrieve_assets
        self.asset_catalog, self.asset_search = retrieve_assets(asset_catalog, profile=scene_profile)
        self.catalog_by_id = validate_asset_catalog(self.asset_catalog)
        self.scene_profile = scene_profile
        self.scene_validator = scene_validator

    def run(self, image_path, output_dir, scene_id=None, planner_attempts=2):
        image_path = Path(image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"input image does not exist: {image_path}")
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        copy_reference_image(image_path, output_dir)
        from .synbody import scene_catalog
        self.asset_catalog, self.asset_search, self._synbody_subject = scene_catalog(
            self.asset_catalog, output_dir, self.scene_profile)
        self.catalog_by_id = validate_asset_catalog(self.asset_catalog)
        scene_id = scene_id or re.sub(r"[^A-Za-z0-9_]", "_", image_path.stem)
        if not scene_id or not scene_id[0].isalpha():
            scene_id = f"scene_{scene_id}"
        write_json(output_dir / "input_manifest.json", {
            "schema_version": "1.0",
            "scene_id": scene_id,
            "image_path": str(image_path),
            "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "prompt_version": PROMPT_VERSION,
            "scene_profile": self.scene_profile,
            "vision_model": getattr(self.vision_client, "model", "test_double_or_unknown"),
            "planner_model": getattr(self.planner_client, "model", "test_double_or_unknown"),
        })

        vision_messages = observation_messages(scene_id, str(image_path), image_data_url(image_path), profile=self.scene_profile)
        review_dir = output_dir / "review"
        review_dir.mkdir(exist_ok=True)
        (review_dir / "vision_prompt.txt").write_text(
            vision_messages[0]["content"] + "\n\n" + vision_messages[1]["content"][0]["text"],
            encoding="utf-8",
        )
        shutil.copy2(image_path, review_dir / f"reference{image_path.suffix.lower()}")
        observation = self.vision_client.complete_json(vision_messages, max_tokens=8192)
        observation["scene_profile"] = self.scene_profile
        write_json(output_dir / "scene_observation.json", observation)
        if getattr(self.vision_client, "last_response_text", None):
            (output_dir / "vision_raw_response.txt").write_text(
                self.vision_client.last_response_text, encoding="utf-8"
            )
        validate_observation(observation, profile=self.scene_profile)
        from .asset_retrieval import retrieve_assets
        self.asset_catalog, self.asset_search = retrieve_assets(self.asset_catalog,
            queries=[obj.get("category", "") for obj in observation["objects"]], profile=self.scene_profile,
            synbody_subject=getattr(self, '_synbody_subject', None))
        self.catalog_by_id = validate_asset_catalog(self.asset_catalog)
        write_json(output_dir / "asset_search.json", self.asset_search)
        write_observation_review(output_dir, observation, self.asset_catalog)
        if observation["scene_id"] != scene_id:
            raise ValueError(
                f"VLM changed scene_id from '{scene_id}' to '{observation['scene_id']}'"
            )

        if planner_attempts < 1:
            raise ValueError("planner_attempts must be at least 1")
        messages = planning_messages(observation, self.asset_catalog, profile=self.scene_profile)
        write_json(output_dir / "review" / "planner_request.json", messages)
        spec = None
        resolved = None
        scenario_normalizations = []
        for attempt in range(1, planner_attempts + 1):
            spec = self.planner_client.complete_json(messages, max_tokens=8192)
            write_json(output_dir / "review" / f"planner_attempt_{attempt}.json", spec)
            scenario_normalizations = normalize_scenario_additions(spec, observation, self.scene_profile)
            if "scene_id" not in spec:
                spec["scene_id"] = observation["scene_id"]
            if self.scene_profile != "generic":
                spec["scene_profile"] = self.scene_profile
            if spec.get("schema_version") == "1.1" and "robot" not in spec:
                spec["robot"] = {
                    "type": "FrankaPanda", "name": "franka",
                    "position_m": [-1.2, 0.0, 0.0],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "joint_positions": [0.0, -0.8, 0.0, -2.2, 0.0, 1.6, 0.8, 0.04, 0.04],
                }
            try:
                resolved, effective_catalog = compile_candidate(
                    spec, observation, self.asset_catalog, self.scene_profile, self.scene_validator)
                write_json(output_dir / "review" / "custom_assets.json", {
                    "schema_version": "1.1", "assets": spec.get("custom_assets", [])
                })
                write_json(output_dir / "review" / "effective_asset_catalog.json", effective_catalog)
                break
            except ValueError as error:
                write_json(output_dir / "review" / f"planner_validation_attempt_{attempt}.json", {
                    "status": "failed", "error": str(error), "attempt": attempt,
                })
                write_json(output_dir / f"planner_invalid_attempt_{attempt}.json", spec)
                if getattr(self.planner_client, "last_response_text", None):
                    (output_dir / f"planner_invalid_attempt_{attempt}.txt").write_text(
                        self.planner_client.last_response_text, encoding="utf-8"
                    )
                if attempt == planner_attempts:
                    write_json(output_dir / "review" / "run_manifest.json", {
                        "schema_version": "1.1", "scene_id": scene_id,
                        "status": "failed", "planner_attempts_used": attempt,
                        "prompt_version": PROMPT_VERSION,
                        "error": str(error),
                    })
                    raise
                messages = planning_repair_messages(observation, self.asset_catalog, spec, str(error), profile=self.scene_profile)
        write_json(output_dir / "scene_spec.json", spec)
        write_json(output_dir / "review" / "run_manifest.json", {
            "schema_version": "1.1", "scene_id": scene_id,
            "status": "passed",
            "planner_attempts_used": attempt,
            "prompt_version": PROMPT_VERSION,
            "reference_image": f"reference{image_path.suffix.lower()}",
            "geometry_adjustments": resolved["geometry_adjustments"],
            "scenario_normalizations": scenario_normalizations,
        })
        if getattr(self.planner_client, "last_response_text", None):
            (output_dir / "planner_raw_response.txt").write_text(
                self.planner_client.last_response_text, encoding="utf-8"
            )

        write_json(output_dir / "resolved_scene.json", resolved)
        write_json(output_dir / "scene_config.json", resolved["omnigibson_config"])
        write_json(output_dir / "validation.json", {
            "schema_version": spec["schema_version"],
            "scene_id": spec["scene_id"],
            "static_validation": "passed",
            "runtime_validation": "not_run",
            "artifacts": {
                "observation": "scene_observation.json",
                "scene_spec": "scene_spec.json",
                "resolved_scene": "resolved_scene.json",
                "omnigibson_config": "scene_config.json",
                "custom_assets": "review/custom_assets.json",
                "effective_asset_catalog": "review/effective_asset_catalog.json",
            },
        })
        return output_dir / "resolved_scene.json"

def write_observation_review(output_dir, observation, asset_catalog):
    review = output_dir / "review"
    review.mkdir(exist_ok=True)
    write_json(review / "base_asset_catalog.json", asset_catalog)
    scene = observation.get("scene", {})
    environment = observation.get("environment", {})
    lines = [f"# {observation['scene_id']} environment", "", scene.get("description", ""), ""]
    for key in ("layout", "boundaries", "surfaces", "spatial_zones", "scale_cues", "occlusions"):
        value = environment.get(key)
        if value:
            body = "\n".join(f"- {item}" for item in value) if isinstance(value, list) else str(value)
            lines.extend([f"## {key.replace('_', ' ').title()}", "", body, ""])
    lines.extend(["## Review and rebuild", "",
                  "Edit `../scene_spec.json` to tune positions, sizes, materials, and `custom_assets`.",
                  "`custom_assets.json` and `effective_asset_catalog.json` are derived review snapshots.",
                  "Run `bash review/rebuild.sh` from the output directory to validate and rebuild JSON; "
                  "add `--render` to render the rebuilt scene.",
                  "The compiler revalidates authored assets and geometry before writing output.", ""])
    (review / "README.md").write_text("\n".join(lines), encoding="utf-8")
    project_root = Path(__file__).resolve().parents[2]
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'REVIEW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        f'export PYTHONPATH={shlex.quote(str(project_root))}:"${{PYTHONPATH:-}}"\n'
        '"${DIGITAL_COUSINS_PYTHON:-python3}" -m hazardtwin3d.reconstruction.cli rebuild '
        '--run-dir "${REVIEW_DIR}/.."\n'
        'if [[ "${1:-}" == "--render" ]]; then\n'
        '  "${OMNIGIBSON_PYTHON:-${DIGITAL_COUSINS_PYTHON:-python3}}" -m hazardtwin3d.reconstruction.runtime '
        '--resolved-scene "${REVIEW_DIR}/../resolved_scene.json" '
        '--output-dir "${REVIEW_DIR}/../render"\n'
        'fi\n'
    )
    (review / "rebuild.sh").write_text(script, encoding="utf-8")


def compile_files(scene_spec_path, asset_catalog_path, output_path):
    resolved = compile_scene(load_json(scene_spec_path), load_asset_catalog(asset_catalog_path))
    write_json(output_path, resolved)
    return resolved
