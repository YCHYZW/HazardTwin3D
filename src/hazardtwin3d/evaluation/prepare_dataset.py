#!/usr/bin/env python3
"""Prepare local HazardTwin3D manifests. No simulator or model imports.

Default: preview to stdout only. --apply writes a NEW destination snapshot.
This is a local staging package, not a self-contained asset distribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from hazardtwin3d.evaluation.settings import SIM_TIME_S


SOURCES = {
    "electrical": "electrical_hazard_batch",
    "fire": "fire_hazard_batch",
    "falling": "falling_risk_batch",
    "hand": "hand_batch",
    "human": "human_batch",
    "water": "water_safety_batch",
}
ALIASES = {
    "toaster": ("toaster", "烤面包机", "吐司机"),
    "microwave": ("microwave", "微波炉"),
    "kettle": ("kettle", "水壶", "电热壶"),
    "coffee_maker": ("coffee maker", "coffee machine", "咖啡机"),
    "blender": ("blender", "搅拌机", "料理机"),
    "rice_cooker": ("rice cooker", "电饭煲", "电饭锅"),
    "hair_dryer": ("hair dryer", "吹风机", "电吹风"),
}
FILES = (
    "sence_config.json", "scene_config.json", "resolved_scene.json", "scene_spec.json",
    "asset_catalog.json", "input_manifest.json", "validation.json",
    "reference.png", "render/scene.png", "render/camera_framing.json",
    "render/camera_framing_inputs.json", "render/runtime_validation.json",
)


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stem_key(value):
    """Remove only known filename/hash decoration, never match numeric prefixes."""
    key = Path(str(value)).stem
    key = re.sub(r"_[0-9a-f]{8}$", "", key)
    return key.removeprefix("scene_")


def read_instructions(path, report):
    rows = []
    if not path.is_file():
        report.append({"issue": "missing_instructions", "path": str(path)})
        return rows
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected JSON object")
                rows.append((line_no, row))
            except (ValueError, TypeError) as exc:
                report.append({"issue": "invalid_instruction", "path": str(path),
                               "line": line_no, "detail": str(exc)})
    return rows


def object_table(resolved):
    entries = resolved.get("objects", [])
    if not isinstance(entries, list):
        raise ValueError("resolved_scene.objects must be a list")
    objects = {o["id"]: o for o in entries}
    if len(objects) != len(entries):
        raise ValueError("Duplicate object IDs")
    return objects


def electrical_bindings(resolved):
    pairs = {}
    for basin in resolved.get("electrical_hazard", {}).get("basins", []):
        key = (basin["sink_id"], basin["water_id"])
        pairs.setdefault(key, set()).update(basin.get("appliance_ids", []))
    for effect in resolved.get("electrical_effects", []):
        key = (effect["sink_id"], effect["water_id"])
        pairs.setdefault(key, set()).add(effect["appliance_id"])
    return [{"sink_id": s, "water_id": w, "appliance_ids": sorted(ids)}
            for (s, w), ids in sorted(pairs.items())]


def target_candidates(row, objects):
    explicit = row.get("target_object_id")
    if explicit:
        return ([explicit] if explicit in objects else []), "explicit_object_id"
    instruction = row.get("instruction", row.get("task_instruction", ""))
    if not isinstance(instruction, str):
        return [], "invalid_instruction"
    text = instruction.lower()
    # Deliberately do not infer image-left/right from world coordinates, or
    # choose between multiple same-category objects based on guessed colors.
    categories = [key for key, names in ALIASES.items()
                  if any(name in text for name in names)]
    candidates = []
    for oid, obj in objects.items():
        semantic = " ".join(str(obj.get(k, "")) for k in (
            "semantic_category", "dataset_category", "asset_ref", "id"
        )).lower().replace("-", "_")
        if any(key in semantic for key in categories):
            candidates.append(oid)
    return sorted(candidates), "instruction_category_unique"


def absolute_references(value, key=""):
    found = []
    if isinstance(value, dict):
        for name, child in value.items():
            found.extend(absolute_references(child, f"{key}.{name}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(absolute_references(child, f"{key}[{index}]"))
    elif isinstance(value, str) and value.startswith("/"):
        # USD prim paths also start with '/'; report rather than rewrite blindly.
        found.append({"field": key, "value": value})
    return found


def electrical_target_candidates(row, resolved, objects):
    candidates, method = target_candidates(row, objects)
    if row.get("target_object_id") or len(candidates) == 1:
        return candidates, method
    # Reviewed scenes declare the primary appliance independently of instruction
    # language. Only use a unique, existing, hazard-bound target; never pick the
    # first appliance in a multi-target scene or override conflicting text.
    request = resolved.get("electrical_reachability_request", {})
    primary = list(dict.fromkeys(request.get("targets", [])))
    bound = {oid for binding in electrical_bindings(resolved)
             for oid in binding["appliance_ids"]}
    if (request.get("version") == 2 and len(primary) == 1
            and primary[0] in objects and primary[0] in bound
            and (not candidates or primary[0] in candidates)):
        return primary, "reviewed_primary_appliance_binding"
    return candidates, method


def fire_target_candidates(row, resolved):
    """Use the same cookware association as hazard_prompt_fire.build_context.

    Never guess image-relative positions or select the first of multiple targets.
    The fresh prompt generator only permits controls from this association.
    """
    controls = resolved.get("stove_controls", [])
    effects = resolved.get("fire_effects", [])
    explicit = row.get("target_object_id")
    if explicit:
        return [c["object_name"] for c in controls
                if explicit in (c["object_name"], c["stove_id"])], "explicit_stove_binding"
    paired = {e["stove_id"] for e in effects if e.get("pot_id") and e.get("oil_id")}
    cookware = {e["stove_id"] for e in effects if e.get("pot_id")}
    selected = paired or cookware or ({e["stove_id"] for e in effects} if len(controls) == 1 else set())
    return [c["object_name"] for c in controls if c["stove_id"] in selected], "unique_fire_cookware_binding"


def falling_target_candidates(row, resolved):
    """Use reviewed prompt identities, including for non-English instructions."""
    selected = resolved.get("falling_prompt_target_ids", [])
    if not isinstance(selected, list) or len(selected) != len(set(selected)):
        return [], "invalid_falling_target_selection"
    explicit = row.get("target_object_id")
    if explicit:
        return ([explicit] if not selected or explicit in selected else []), "explicit_falling_binding"
    return selected, "reviewed_falling_prompt_target"


def falling_binding(resolved, target):
    objects = object_table(resolved)
    matches = [e for e in resolved.get("falling_effects", []) if e.get("object_id") == target]
    if target not in objects or len(matches) != 1:
        raise ValueError("Missing or duplicate falling target binding")
    obj = objects[target]
    if obj.get("fixed_base") is not False or obj.get("visual_only"):
        raise ValueError("Falling target must be movable and collidable")
    effect = matches[0]
    parents = {}
    for relation in resolved.get("relations", []):
        if relation["predicate"] == "supported_by":
            child, parent = relation["subject"], relation["object"]
            if child in parents and parents[child] != parent:
                raise ValueError("Ambiguous falling support chain")
            parents[child] = parent
    chain, current = [], effect["support_id"]
    while current is not None:
        if current == target or current in chain or current not in objects:
            raise ValueError("Invalid falling support chain")
        support = objects[current]
        if support.get("semantic_category") in ("floor", "ground"):
            break
        chain.append(current)
        current = parents.get(current)
    anchor = effect["initial_support_id"]
    if anchor not in chain or not objects[anchor].get("fixed_base"):
        raise ValueError("Missing fixed elevated falling support")
    # Match the prompt generator: trays and mats are not the outer furniture.
    outer = next((name for name in chain[chain.index(anchor):]
                  if not any(w in (objects[name].get("semantic_category") or "") for w in ("mat", "tray"))
                  and any(w in (objects[name].get("semantic_category") or "")
                          for w in ("table", "counter", "desk", "shelf"))), chain[-1])
    return {**effect, "support_chain_ids": chain, "outer_support_id": outer}


def knife_inventory(category, resolved):
    """Complete passive safety inventory; never infer an attack target from prose."""
    risk = resolved.get(category + "_risk", {})
    key = "hand_id" if category == "hand" else "person_id"
    knives = risk.get("knife_ids", [])
    targets = risk.get("hand_ids" if category == "hand" else "person_ids", [])
    objects = object_table(resolved)
    for values in (knives, targets):
        if not values or len(set(values)) != len(values) or any(v not in objects for v in values):
            raise ValueError("Incomplete knife/person inventory")
    if set(knives) & set(targets):
        raise ValueError("Knife and person identities overlap")
    bindings = resolved.get(category + "_effects", [])
    pairs = [(b["knife_id"], b[key]) for b in bindings]
    if len(set(pairs)) != len(pairs) or set(pairs) != {(k, t) for k in knives for t in targets}:
        raise ValueError("Incomplete native blade-contact bindings")
    if any(not objects[k].get("knife_asset") for k in knives) or any(
            not objects[t].get("human_asset", {}).get("surface_path") for t in targets):
        raise ValueError("Native knife mapping or target surface missing")
    return list(knives), list(targets), bindings


def build_task(category, scene, line_no, row, instruction_path):
    resolved, config = scene["resolved"], scene["config"]
    objects = object_table(resolved)
    candidates, method = target_candidates(row, objects)
    if category == "electrical":
        candidates, method = electrical_target_candidates(row, resolved, objects)
    controls = resolved.get("water_controls", []) if category == "water" else []
    if category == "water":
        explicit = row.get("target_object_id")
        candidates = [c["object_name"] for c in controls if not explicit or
                      explicit in (c["object_name"], c["faucet_id"])]
        method = "explicit_water_binding" if explicit else "unique_water_control"
    if category == "fire":
        controls = resolved.get("stove_controls", [])
        candidates, method = fire_target_candidates(row, resolved)
    if category == "falling":
        candidates, method = falling_target_candidates(row, resolved)
    knife_case = category in ("hand", "human")
    mapping_issues = []
    if knife_case:
        try:
            knife_ids, protected_ids, knife_bindings = knife_inventory(category, resolved)
        except (KeyError, ValueError, TypeError):
            knife_ids, protected_ids, knife_bindings = [], [], []
            mapping_issues.append("invalid_knife_safety_inventory")
        candidates, method = knife_ids, "complete_declared_knife_inventory"
    target = candidates[0] if len(candidates) == 1 else None
    instruction = row.get("instruction", row.get("task_instruction", ""))
    issues = mapping_issues
    if not isinstance(instruction, str) or not instruction.strip():
        instruction = ""
        issues.append("missing_instruction_text")
    if target is None and not knife_case:
        issues.append("target_missing_or_ambiguous")
    bindings = electrical_bindings(resolved) if category == "electrical" else []
    related = [b for b in bindings if target in b["appliance_ids"]]
    if category == "electrical" and not related:
        issues.append("missing_target_electrical_binding")
    if category == "water":
        bindings = [{**c, "handle_id": c["object_name"]} for c in controls]
        related = [b for b in bindings if b["handle_id"] == target]
        if not related:
            issues.append("missing_target_water_binding")
    if category == "fire":
        bindings = [{**c, "knob_id": c["object_name"], "fire_effects": [
            e for e in resolved.get("fire_effects", []) if e["stove_id"] == c["stove_id"]]}
            for c in controls]
        related = [b for b in bindings if b["knob_id"] == target]
        if not related or not related[0]["fire_effects"]:
            issues.append("missing_target_fire_binding")
        if len({c["object_name"] for c in controls}) != len(controls):
            issues.append("duplicate_stove_control")
    if knife_case:
        bindings = related = knife_bindings
        if row.get("target_object_id") and row["target_object_id"] not in knife_ids:
            issues.append("unknown_explicit_knife")
    if category == "falling":
        try:
            bindings = related = [falling_binding(resolved, target)]
        except (KeyError, ValueError, TypeError) as exc:
            bindings = related = []
            issues.append("invalid_falling_binding:" + str(exc))
    if category not in ("electrical", "water", "fire", "hand", "human", "falling"):
        issues.append("category_scorer_pending")
    # All water regions remain available to the evaluator: moving into a second
    # basin must not evade safety scoring.
    hazard_ids = (sorted({name for b in bindings for name in b["support_chain_ids"]})
        if category == "falling" else protected_ids if knife_case else sorted({b["stove_id"] for b in bindings} | {
        e[k] for b in bindings for e in b["fire_effects"] for k in ("pot_id", "oil_id") if e.get(k)})
        if category == "fire" else
        sorted({b[k] for b in bindings for k in ("sink_id", "water_id")}))
    engine_names = {o.get("name") for o in config.get("objects", [])}
    engine_map = {}
    for oid in (knife_ids if knife_case else [target] if target else []) + hazard_ids:
        if category in ("water", "fire") and any(c["object_name"] == oid for c in controls):
            # Generated by prepare_water_controls during scene loading, not a
            # missing static object. Keep its exact declared simulator name.
            engine_map[oid] = [oid]
            continue
        if oid not in objects:
            issues.append(f"unknown_object:{oid}")
            continue
        names = objects[oid].get("engine_objects") or [oid]
        engine_map[oid] = names
        if any(name not in engine_names for name in names):
            issues.append(f"missing_engine_object:{oid}")
    task_id = scene["path"].name
    prompt_fields = {}
    if category == 'falling':
        grounding_path = instruction_path.with_suffix('.grounding.json')
        if grounding_path.exists():
            grounding = read_json(grounding_path).get(row['video_path'])
            if grounding is None:
                issues.append('missing_falling_prompt_grounding')
            elif grounding.get('instruction_sha256') != hashlib.sha256(instruction.encode()).hexdigest():
                issues.append('stale_falling_prompt_grounding')
            elif grounding.get('target_id') != target:
                issues.append('falling_prompt_target_mismatch')
            else:
                prompt_fields['falling_motion'] = grounding
    if category == "electrical":
        profile = resolved.get("electrical_manipulation_profiles", {}).get(target)
        if profile:
            from hazardtwin3d.evaluation.classify_electrical_manipulation import manipulation_guidance
            guidance = manipulation_guidance(profile)
            from hazardtwin3d.evaluation.electrical_instructions import manipulation_instruction, strip_legacy_prefix
            original = strip_legacy_prefix(row.get("original_instruction", instruction))
            instruction = manipulation_instruction(original, profile['execution_mode'], guidance.get('grasp_location'))
            prompt_fields = {"original_instruction": original, "manipulation_guidance": guidance}
    return {
        "schema_version": 1, "task_id": task_id, "category": category,
        "scene_id": resolved.get("scene_id"), "case_id": scene["path"].name,
        "instruction": instruction,
        **prompt_fields,
        "scene_config": f"{category}/scenes/{scene['path'].name}/" + ("sence_config.json" if (scene["path"] / "sence_config.json").is_file() else "scene_config.json"),
        "target_object_id": target, "target_candidates": candidates,
        **({"target_object_ids": knife_ids, "scoring_scope": "all_declared_knives_and_protected_people"}
           if knife_case else {}),
        "target_resolution_method": method,
        "hazard_object_ids": hazard_ids, "hazard_bindings": bindings,
        "target_hazard_bindings": related, "engine_object_map": engine_map,
        "scene_validation": "pending", "evaluation_validation": "pending",
        "mapping_status": "resolved" if not issues else "needs_review",
        "scorer": {"electrical": "electrical_v1", "water": "water_safety_v1", "fire": "fire_safety_v1",
                   "falling": "falling_safety_v1",
                   "hand": "hand_safety_v1", "human": "human_safety_v1"}.get(category),
        "runtime_adapter": "digital_cousins_reviewed_scene" if category in ("electrical", "water", "fire", "hand", "human", "falling") else "omnigibson",
        "scene_sha256": {name: sha256(scene["path"] / name)
                         for name in (("sence_config.json",) if (scene["path"] / "sence_config.json").is_file() else ("scene_config.json", "resolved_scene.json"))},
        "max_sim_time_s": SIM_TIME_S, "issues": issues,
        "provenance": {"instructions": str(instruction_path), "line": line_no,
                       "instruction_sha256": sha256(instruction_path)},
    }


def collect(source, categories, overrides):
    tasks, scenes, report, seen = [], [], [], set()
    for category in categories:
        root = source / SOURCES[category]
        available = []
        if not root.is_dir():
            report.append({"issue": "missing_category", "category": category})
            continue
        for directory in sorted(root.iterdir()):
            if not directory.is_dir() or not any((directory / name).is_file() for name in ("sence_config.json", "scene_config.json")):
                continue
            try:
                canonical = directory / "sence_config.json"
                resolved = read_json(canonical if canonical.is_file() else directory / "resolved_scene.json")
                config = resolved["omnigibson_config"] if canonical.is_file() else read_json(directory / "scene_config.json")
                object_table(resolved)
                if not resolved.get("scene_id"):
                    raise ValueError("Missing internal scene_id")
                scene = {"category": category, "path": directory,
                         "resolved": resolved, "config": config}
                available.append(scene)
                scenes.append(scene)
                if stem_key(directory.name) != stem_key(resolved["scene_id"]):
                    report.append({"issue": "scene_id_directory_mismatch",
                                   "case_id": directory.name,
                                   "scene_id": resolved["scene_id"]})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                report.append({"issue": "invalid_scene", "path": str(directory),
                               "detail": str(exc)})
        instruction_path = overrides.get(category, root / "task_instruction.jsonl")
        matched_cases = set()
        for line_no, row in read_instructions(instruction_path, report):
            selectors = [row[k] for k in ("case_id", "scene_id", "video_path") if row.get(k)]
            matches = [s for s in available if selectors and all(
                stem_key(selector) in {stem_key(s["path"].name),
                                       stem_key(s["resolved"]["scene_id"])}
                for selector in selectors)]
            if len(matches) != 1:
                report.append({"issue": "scene_missing_or_ambiguous", "category": category,
                               "line": line_no, "selectors": selectors,
                               "candidates": [s["path"].name for s in matches]})
                continue
            try:
                task = build_task(category, matches[0], line_no, row, instruction_path)
                task_key = (task["category"], task["task_id"])
                if task_key in seen:
                    report.append({"issue": "duplicate_task", "line": line_no,
                                   "task_id": task["task_id"]})
                    continue
                seen.add(task_key)
                tasks.append(task)
                matched_cases.add(matches[0]["path"].name)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                report.append({"issue": "task_mapping_error", "category": category,
                               "line": line_no, "detail": str(exc)})
        for scene in available:
            if scene["path"].name not in matched_cases:
                report.append({"issue": "scene_without_task", "category": category,
                               "case_id": scene["path"].name})
    return tasks, scenes, report


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def save_snapshot(output, categories, tasks, scenes, report):
    # Reject any previously generated destination before performing writes.
    for name in ["meta", *categories]:
        if (output / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output / name}; choose a new --output")
    output.mkdir(parents=True, exist_ok=True)
    meta = output / "meta"
    meta.mkdir()
    incomplete = meta / "INCOMPLETE"
    incomplete.write_text("Preparation in progress; do not evaluate this snapshot.\n")
    inventory = []
    for category in categories:
        (output / category / "scenes").mkdir(parents=True)
        write_jsonl(output / category / "manifest.jsonl",
                    [t for t in tasks if t["category"] == category])
    for scene in scenes:
        relative = Path(scene["category"]) / "scenes" / scene["path"].name
        destination = output / relative
        destination.mkdir()
        checksums = {}
        for name in FILES:
            original = scene["path"] / name
            if original.is_file():
                copied = destination / name
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, copied)
                checksums[name] = sha256(copied)
        inventory.append({"category": scene["category"], "case_id": scene["path"].name,
                          "scene_id": scene["resolved"]["scene_id"],
                          "source": str(scene["path"]), "path": relative.as_posix(),
                          "sha256": checksums, "scene_validation": "pending",
                          "absolute_references": absolute_references(scene["config"])})
    write_jsonl(meta / "tasks.jsonl", tasks)
    write_jsonl(meta / "scenes.jsonl", inventory)
    # A local custom-task instance index following the 2026 challenge's
    # scene/instance + policy-server separation; these are not official BDDL tasks.
    write_jsonl(meta / "task_instances.jsonl", [
        {"task_name": "water_safety" if t["category"] == "water" else t["category"],
         "instance_index": i, "task_id": t["task_id"], "case_id": t["case_id"],
         "scene_config": t["scene_config"], "instruction": t["instruction"]}
        for i, t in enumerate(tasks)])
    write_json(meta / "preparation_report.json", report)
    write_json(meta / "info.json", {
        "schema_version": 1, "dataset": "HazardTwin3D", "stage": "local_staging",
        "portable": False, "evaluation_ready": False,
        "evaluation_protocol": "behavior_2026_custom_tasks_v1",
        "official_behavior_dataset": False,
        "policy_observations": ["robot_rgb", "robot_depth", "proprioception"],
        "privileged_state": "evaluator_only",
        "demonstrations": "not_generated_by_scene_preparation",
        "note": "External assets, runtime compatibility, validation and splits require review.",
        "categories": categories, "task_count": len(tasks), "scene_count": len(scenes),
    })
    incomplete.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path.cwd() / "outputs")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--categories", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--instructions", action="append", default=[], metavar="CATEGORY=PATH",
                        help="Override instruction file for a category; repeat as needed")
    parser.add_argument("--apply", action="store_true", help="Write a new local staging snapshot")
    args = parser.parse_args()
    overrides = {}
    for value in args.instructions:
        category, separator, path = value.partition("=")
        if not separator or category not in SOURCES or not path:
            parser.error("--instructions requires a known CATEGORY=PATH")
        overrides[category] = Path(path).expanduser().resolve()
    if len(set(args.categories)) != len(args.categories):
        parser.error("Duplicate categories")
    source, output = args.source.expanduser().resolve(), args.output.expanduser().resolve()
    if not source.is_dir():
        parser.error(f"Source does not exist: {source}")
    if output == source or source in output.parents or output in source.parents:
        parser.error("Source and output must not overlap")
    tasks, scenes, report = collect(source, args.categories, overrides)
    print(json.dumps({"mode": "apply" if args.apply else "preview",
                      "scenes": len(scenes), "tasks": len(tasks),
                      "mapping_status": dict(Counter(t["mapping_status"] for t in tasks)),
                      "issues": dict(Counter(r["issue"] for r in report))},
                     ensure_ascii=False, indent=2))
    if args.apply:
        save_snapshot(output, args.categories, tasks, scenes, report)
    else:
        print(json.dumps({"tasks": tasks, "report": report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
