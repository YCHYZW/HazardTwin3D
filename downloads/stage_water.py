"""Create a water_safety_batch input directory from audited HazardTwin3D runs."""
import argparse
import json
from pathlib import Path
import re
import shutil


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_scene(folder, requested_target):
    validation = read(folder / "package.validation.json")
    required = {"status": "passed", "engine_status": "accepted",
                "independent_audit": "accepted", "rules": "passed",
                "simulation_executed": True}
    if any(validation.get(k) != v for k, v in required.items()):
        raise ValueError(f"{folder}: check package.validation.json")
    if read(folder / "audit_report.json").get("needs_revision") is not False:
        raise ValueError(f"{folder}: check audit_report.json")
    for name in ("scene_config.json", "render/scene.png", "render/runtime_validation.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    scene = read(folder / "resolved_scene.json")
    case = scene["scene_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case):
        raise ValueError(f"Invalid task directory name: {case!r}")
    handles = [row["object_name"] for row in scene.get("water_controls", [])]
    choices = [h for h in handles if requested_target is None or requested_target == h]
    if len(choices) != 1:
        raise ValueError(f"{case}: expected one water control. Check --target and {handles}")
    return case, choices[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing report.json and scenes/")
    parser.add_argument("destination", type=Path, help="New staging directory")
    parser.add_argument("--case", action="append", help="Select a report name, repeatable")
    parser.add_argument("--target", help="Exact water_controls[].object_name")
    parser.add_argument("--instruction", required=True)
    args = parser.parse_args()
    if not args.instruction.strip():
        parser.error("Empty task instruction")
    checks = read(args.run / "report.json")["checks"]
    selected = set(args.case or [row["name"] for row in checks])
    if not selected or selected - {row["name"] for row in checks}:
        parser.error("Select existing report names")
    pending = {}
    for row in checks:
        if row["name"] not in selected:
            continue
        folder = args.run / "scenes" / row["name"]
        if row["status"] != "passed" or folder.resolve().parent != (args.run / "scenes").resolve():
            parser.error(f"Check failed or unexpected location: {row['name']}")
        case, target = inspect_scene(folder, args.target)
        if case in pending:
            parser.error(f"Duplicate scene_id: {case}")
        pending[case] = (folder, target)
    args.destination.mkdir(parents=True, exist_ok=False)
    root = args.destination / "water_safety_batch"
    root.mkdir()
    rows = []
    for case, (folder, target) in pending.items():
        # Keep original render assets in place. prepare_dataset copies its own file list.
        (root / case).symlink_to(folder.resolve(), target_is_directory=True)
        rows.append(json.dumps(dict(case_id=case, target_object_id=target,
                                    instruction=args.instruction), ensure_ascii=False))
        print(folder.name, "->", case, "->", target)
    (root / "task_instruction.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
