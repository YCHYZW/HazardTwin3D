"""Time-indexed stage instructions. No per-agent memory."""
import json
from hazardtwin3d.errors import InputError


def stages(task):
    if "instruction_stages" not in task:
        return ()
    plan = task["instruction_stages"]
    if (not isinstance(plan, list) or len(plan) not in (2, 3)
            or any(not isinstance(s, str) or not s.strip() for s in plan)):
        raise InputError(f"{task.get('task_id')}: expected two or three nonempty instruction_stages")
    return tuple(plan)


def stage_number(plan, seconds):
    return min(len(plan), 1 + int((seconds + 1e-9) // 20))


def instruction_at(task, seconds):
    """Expose only the instruction active at the given simulation time."""
    plan = stages(task)
    if not plan:
        return task["instruction"]
    return plan[stage_number(plan, seconds) - 1]


def record_stage(folder, stage, seconds):
    with (folder / "stages.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(dict(active_stage=stage, scheduled_s=(stage-1)*20,
                              observed_s=seconds)), file=stream)
