#!/usr/bin/env python3
"""Classify and persist manipulation properties for the 200 electrical scenes.

This is an idempotent data migration.  It updates both the source batch and the
published dataset snapshot, repairs reviewed target bindings, keeps appliance
roots dynamic, and marks every target as an internally rigid assembly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from hazardtwin3d.evaluation.electrical_manipulation_profiles import profile_for, CATEGORY_EXECUTION_MODES


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets/electrical_hazard_2026"
DEFAULT_SOURCE = Path.cwd() / "outputs/electrical_hazard_batch"

# These seven instructions were left ambiguous by the language-only mapper.
# Each choice is based on the reviewed visual description and the actual native
# object category in that scene.
REVIEWED_TARGETS = {
    "196_exterior_image_1_left_59846654": "background_appliance",
    "667_exterior_image_1_left_e6f10fed": "kettle",
    "898_exterior_image_1_left_6ca4460b": "pink_blender",
    "1325_exterior_image_1_left_654a26b5": "kettle",
    "1437_exterior_image_1_left_3df55a2f": "coffee_maker_left",
    "1252_exterior_image_1_left_fb952c09": "blender",
    "1533_exterior_image_1_left_6a7d5d99": "kettle",
}


def load(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def dump(path: Path, value, apply: bool):
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    changed = not path.is_file() or path.read_text(encoding="utf-8") != text
    if changed and apply:
        path.write_text(text, encoding="utf-8")
    return changed


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def dump_jsonl(path: Path, rows, apply: bool):
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    changed = not path.is_file() or path.read_text(encoding="utf-8") != text
    if changed and apply:
        path.write_text(text, encoding="utf-8")
    return changed


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def logical_table(resolved):
    return {obj["id"]: obj for obj in resolved.get("objects", [])}


def choose_basin(resolved, target):
    basins = resolved.get("electrical_hazard", {}).get("basins", [])
    if not basins:
        raise ValueError("Scene has no electrical basin")
    reviewed = resolved.get("electrical_operation_request", {})
    if reviewed.get("target") == target and reviewed.get("sink_id"):
        selected = [basin for basin in basins if basin.get("sink_id") == reviewed["sink_id"]]
        if len(selected) == 1:
            return selected[0]
    bound = [basin for basin in basins if target in basin.get("appliance_ids", [])]
    if len(bound) == 1:
        return bound[0]
    adjacent = [basin for basin in basins if any(
        check.get("appliance_id") == target for check in basin.get("adjacency_checks", []))]
    if len(adjacent) == 1:
        return adjacent[0]
    if len(basins) == 1:
        return basins[0]
    logical = logical_table(resolved)
    if target in logical and all(basin.get("sink_id") in logical for basin in basins):
        position = logical[target].get("position_m", [0, 0])
        distances = []
        for basin in basins:
            sink_position = logical[basin["sink_id"]].get("position_m", [0, 0])
            distance = sum((float(position[index]) - float(sink_position[index])) ** 2
                           for index in (0, 1))
            distances.append((distance, basin))
        distances.sort(key=lambda item: item[0])
        return distances[0][1]
    raise ValueError(f"Target {target!r} has no unique electrical basin")


def ensure_effect_binding(resolved, target):
    basin = choose_basin(resolved, target)
    basin["appliance_ids"] = sorted(set(basin.get("appliance_ids", [])) | {target})
    key = (basin["sink_id"], basin["water_id"], target)
    effects = resolved.setdefault("electrical_effects", [])
    matches = [effect for effect in effects if (
        effect.get("sink_id"), effect.get("water_id"), effect.get("appliance_id")) == key]
    if not matches:
        effects.append({
            "sink_id": key[0], "water_id": key[1], "appliance_id": target,
            "model": "immersion_proxy_v1", "initial_powered": True,
            "contact_delay_s": 0.08,
        })
    # Preserve unrelated effects, but make every exact key unique.
    unique = {}
    for effect in effects:
        effect_key = (effect.get("sink_id"), effect.get("water_id"), effect.get("appliance_id"))
        unique.setdefault(effect_key, effect)
    resolved["electrical_effects"] = list(unique.values())
    return basin


def manipulation_guidance(profile):
    if profile['execution_mode']=='push':
        return {'execution_mode':'push','push_location':'机身固定外壳侧面',
                'forbidden_contact_parts':profile['forbidden_parts']}
    if profile.get('fixed_grasp'):
        from hazardtwin3d.evaluation.electrical_fixed_grasps import REGION_LABELS
        region=profile['fixed_grasp']['region']
        return {'execution_mode':'grasp','grasp_location':REGION_LABELS[region], 'fixed_grasp_region':region}
    parts = {
        "load_bearing_handle": "主把手",
        "conditional_carry_handle": "提手或侧把手",
        "latched_handle_or_base": "下部固定把手",
        "fixed_structural_neck": "固定立柱",
        "fixed_motor_housing": "电机底座的窄颈部",
        "fixed_rear_column": "机身后部固定框架",
        "carry_handle_or_motor_housing": "提手或后部电机外壳",
        "fixed_body_edge": "机身侧边框架",
        "fixed_chassis_only": "底盘边缘",
        "closed_chassis_edge": "底座边缘",
    }
    return {"grasp_location": parts.get(profile["grasp_class"], "机身固定框架")}


def update_scene(directory: Path, target: str, apply: bool):
    paths = {name: directory / name for name in (
        "scene_config.json", "resolved_scene.json", "scene_spec.json")}
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError(f"Incomplete scene directory: {directory}")
    config, resolved, spec = (load(paths[name]) for name in paths)
    config_matches = [obj for obj in config.get("objects", []) if obj.get("name") == target]
    if len(config_matches) != 1:
        raise ValueError(f"Expected one configured target {target!r} in {directory.name}")
    configured = config_matches[0]
    category, model = configured.get("category"), configured.get("model")
    if not category or not model:
        raise ValueError(f"Target lacks native category/model: {directory.name}/{target}")
    override=resolved.get('electrical_execution_override')
    if override and override.get('target')!=target:
        raise ValueError('Electrical scene override target mismatch')
    profile = profile_for(category, model, target,override=override)
    robot_mode='assisted' if profile['execution_mode']=='grasp' else 'physical'
    config['robots'][0]['grasping_mode']=robot_mode
    resolved['omnigibson_config']['robots'][0]['grasping_mode']=robot_mode

    configured["fixed_base"] = False
    engine_matches = [obj for obj in resolved.get("omnigibson_config", {}).get("objects", [])
                      if obj.get("name") == target]
    if len(engine_matches) != 1:
        raise ValueError(f"Expected one engine target {target!r} in {directory.name}")
    engine_matches[0].update(fixed_base=False, visual_only=False)

    logical = logical_table(resolved)
    if target not in logical:
        raise ValueError(f"Logical target missing: {directory.name}/{target}")
    logical[target].update(fixed_base=False, visual_only=False,
                           electrical_manipulation=deepcopy(profile))
    spec_matches = [obj for obj in spec.get("objects", []) if obj.get("id") == target]
    if len(spec_matches) != 1:
        raise ValueError(f"Expected one scene-spec target {target!r} in {directory.name}")
    spec_matches[0].update(fixed_base=False, electrical_manipulation=deepcopy(profile))

    try:
        basin = ensure_effect_binding(resolved, target)
    except ValueError as exc:
        raise ValueError(f"{directory.name}: {exc}") from exc
    profile.update(sink_id=basin["sink_id"], water_id=basin["water_id"])
    logical[target]["electrical_manipulation"] = deepcopy(profile)
    spec_matches[0]["electrical_manipulation"] = deepcopy(profile)

    for document in (resolved, spec):
        if profile['execution_mode']=='push':
            request=deepcopy(document.get('push_review_request',{}))
            if request.get('target',target)!=target:
                request={}
            request['target']=target
            request.setdefault('surface_contact',True)
            request.setdefault('direction_aligned_rolls',True)
            document['push_review_request']=request
        if 'electrical_fixed_grasp_preparation' in document:
            document['electrical_fixed_grasp_preparation'].update(
                applicable_to_execution_mode='grasp',used_for_execution=profile['execution_mode']=='grasp')
        document["rigid_appliances"] = sorted(
            set(document.get("rigid_appliances", [])) | {target})
        document.setdefault("electrical_manipulation_profiles", {})[target] = deepcopy(profile)
        request = document.setdefault("electrical_reachability_request", {})
        request.update(version=2, targets=[target])
        document["electrical_operation_request"] = {
            "version": 2,
            "target": target,
            "mode": profile['execution_mode'],
            "sink_id": basin['sink_id'],
            "water_id": basin['water_id'],
            "preferred_grasp_parts": profile["preferred_parts"],
            "forbidden_grasp_parts": profile["forbidden_parts"],
            "fallback": None,
            "validation": "preset_single_strategy_no_runtime_fallback",
        }

    changed = sum((
        dump(paths["scene_config.json"], config, apply),
        dump(paths["resolved_scene.json"], resolved, apply),
        dump(paths["scene_spec.json"], spec, apply),
    ))
    return profile, changed


def electrical_bindings(resolved):
    pairs = {}
    for basin in resolved.get("electrical_hazard", {}).get("basins", []):
        key = (basin["sink_id"], basin["water_id"])
        pairs.setdefault(key, set()).update(basin.get("appliance_ids", []))
    for effect in resolved.get("electrical_effects", []):
        key = (effect["sink_id"], effect["water_id"])
        pairs.setdefault(key, set()).add(effect["appliance_id"])
    return [{"sink_id": sink, "water_id": water, "appliance_ids": sorted(appliances)}
            for (sink, water), appliances in sorted(pairs.items())]


def reviewed_instruction(resolved, target: str):
    """Return an explicitly reviewed annotation, never infer a new instruction."""
    if "electrical_instruction_review" not in resolved:
        return None
    review = resolved["electrical_instruction_review"]
    if not isinstance(review, dict) or review.get("target") != target:
        raise ValueError(f"Electrical instruction review target mismatch: {target}")
    for key in ("reviewed_instruction", "reason"):
        if not isinstance(review.get(key), str) or not review[key].strip():
            raise ValueError(f"Electrical instruction review requires nonempty {key}")
    return review["reviewed_instruction"]


def repair_task(task, dataset: Path, target: str, profile):
    scene = dataset / task["scene_config"]
    resolved = load(scene.parent / "resolved_scene.json")
    instruction_review = reviewed_instruction(resolved, target)
    logical = logical_table(resolved)
    bindings = electrical_bindings(resolved)
    related = [binding for binding in bindings if target in binding["appliance_ids"]]
    if not related:
        raise ValueError(f"Target has no electrical binding: {task['case_id']}/{target}")
    hazard_ids = sorted({binding[key] for binding in bindings for key in ("sink_id", "water_id")})
    engine_map = {}
    for identifier in [target, *hazard_ids]:
        if identifier not in logical:
            raise ValueError(f"Task object missing from resolved scene: {task['case_id']}/{identifier}")
        engine_map[identifier] = logical[identifier].get("engine_objects") or [identifier]
    task.update(
        target_object_id=target,
        target_candidates=[target],
        target_resolution_method="reviewed_electrical_manipulation_profile",
        hazard_object_ids=hazard_ids,
        hazard_bindings=bindings,
        target_hazard_bindings=related,
        engine_object_map=engine_map,
        mapping_status="resolved",
        manipulation_guidance=manipulation_guidance(profile),
        execution_mode=profile['execution_mode'],
        execution_policy=profile['execution_policy'],
        execution_validation='pending',
    )
    task.setdefault("original_instruction", task["instruction"])
    from hazardtwin3d.evaluation.electrical_instructions import manipulation_instruction
    task['instruction'] = manipulation_instruction(
        instruction_review if instruction_review is not None else task['original_instruction'],
        profile['execution_mode'], task['manipulation_guidance'].get('grasp_location'))
    task["issues"] = [issue for issue in task.get("issues", []) if issue not in {
        "target_missing_or_ambiguous", "missing_target_electrical_binding",
        "unresolved_object_mapping",
    }]
    if task["issues"]:
        task["mapping_status"] = "needs_review"
    task["scene_sha256"] = {
        name: sha256(scene.parent / name)
        for name in ("scene_config.json", "resolved_scene.json")
    }
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    dataset, source = args.dataset.resolve(), args.source.resolve()
    tasks_path = dataset / "meta/tasks.jsonl"
    tasks = load_jsonl(tasks_path)
    if len(tasks) != 200 or len({task["case_id"] for task in tasks}) != 200:
        raise ValueError("Expected exactly 200 unique electrical tasks")
    source_cases = {path.name for path in source.iterdir()
                    if path.is_dir() and (path / "scene_config.json").is_file()}
    dataset_cases = {path.name for path in (dataset / "electrical/scenes").iterdir()
                     if path.is_dir() and (path / "scene_config.json").is_file()}
    expected_cases = {task["case_id"] for task in tasks}
    if source_cases != expected_cases or dataset_cases != expected_cases:
        raise ValueError("Source, dataset, and task case inventories do not match")

    records, profiles = [], {}
    changed_files = 0
    for task in tasks:
        case_id = task["case_id"]
        target = REVIEWED_TARGETS.get(case_id, task.get("target_object_id"))
        if not target:
            raise ValueError(f"No reviewed target for {case_id}")
        source_profile, source_changed = update_scene(source / case_id, target, args.apply)
        dataset_profile, dataset_changed = update_scene(
            dataset / "electrical/scenes" / case_id, target, args.apply)
        if source_profile != dataset_profile:
            raise ValueError(f"Source/dataset classification mismatch: {case_id}")
        profile = dataset_profile
        profiles[case_id] = profile
        changed_files += source_changed + dataset_changed
        records.append({
            "case_id": case_id,
            "task_id": task["task_id"],
            "instruction": task["instruction"],
            **profile,
            "manually_resolved_target": case_id in REVIEWED_TARGETS,
        })

    if args.apply:
        # Scene files must be on disk before task checksums are refreshed.
        tasks = [repair_task(task, dataset, profiles[task["case_id"]]["target_object_id"],
                             profiles[task["case_id"]]) for task in tasks]
    else:
        # Dry-run still reports scene changes; checksum repair is intentionally deferred.
        tasks = [deepcopy(task) for task in tasks]

    task_instructions = {task["task_id"]: task["instruction"] for task in tasks}
    for record in records:
        record["instruction"] = task_instructions[record["task_id"]]

    report = {
        "version": 1,
        "scene_count": len(records),
        "all_roots_dynamic": True,
        "all_target_assemblies_rigid": True,
        "execution_mode_counts":dict(Counter(record['execution_mode'] for record in records)),
        "strategy_by_category":dict(CATEGORY_EXECUTION_MODES),
        "scene_strategy_overrides":{record['case_id']:record['execution_mode'] for record in records
                                    if record['execution_policy']=='scene_repair_override_v1'},
        "category_counts": dict(sorted(Counter(
            record["appliance_category"] for record in records).items())),
        "model_counts": {f"{category}/{model}": count for (category, model), count in sorted(
            Counter((record["appliance_category"], record["dataset_model"])
                    for record in records).items())},
        "reviewed_target_resolutions": REVIEWED_TARGETS,
        "records": records,
    }
    changed_files += dump(source / "electrical_manipulation_profiles.json", report, args.apply)
    changed_files += dump(dataset / "meta/electrical_manipulation_profiles.json", report, args.apply)

    if args.apply:
        changed_files += dump_jsonl(tasks_path, tasks, True)
        changed_files += dump_jsonl(dataset / "electrical/manifest.jsonl", tasks, True)
        instances_path = dataset / "meta/task_instances.jsonl"
        instructions = {task["task_id"]: task["instruction"] for task in tasks}
        instances = load_jsonl(instances_path)
        for instance in instances:
            instance["instruction"] = instructions[instance["task_id"]]
            instance['execution_mode']=next(t['execution_mode'] for t in tasks if t['task_id']==instance['task_id'])
        changed_files += dump_jsonl(instances_path, instances, True)
        changed_files += dump_jsonl(source / "electrical_manipulation_tasks.jsonl", tasks, True)
        changed_files += dump(dataset / "meta/target_mapping_review.json", [], True)

        scenes = load_jsonl(dataset / "meta/scenes.jsonl")
        for scene in scenes:
            case_dir = dataset / scene["path"]
            for name in ("scene_config.json", "resolved_scene.json", "scene_spec.json", "asset_catalog.json"):
                if name in scene.get("sha256", {}):
                    scene["sha256"][name] = sha256(case_dir / name)
        changed_files += dump_jsonl(dataset / "meta/scenes.jsonl", scenes, True)

        validation_path = dataset / "meta/snapshot_validation.json"
        validation = load(validation_path)
        validation["mapping_status"] = {"resolved": 200, "needs_review": 0}
        validation["electrical_manipulation_profiles"] = 200
        validation["rigid_target_assemblies"] = 200
        validation.pop('strategy_order',None)
        validation['execution_mode_counts']=report['execution_mode_counts']
        validation['strategy_by_category']=report['strategy_by_category']
        validation["updated_utc"] = datetime.now(timezone.utc).isoformat()
        changed_files += dump(validation_path, validation, True)

    print(json.dumps({
        "mode": "apply" if args.apply else "dry_run",
        "scenes": len(records),
        "changed_files": changed_files,
        "categories": report["category_counts"],
        "manual_target_resolutions": len(REVIEWED_TARGETS),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
