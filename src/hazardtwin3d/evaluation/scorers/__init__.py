"""Select a scorer from the task contract."""
from hazardtwin3d.evaluation.scorers.electrical import ElectricalScorer

def _category_scorer(task, initial, settings):
    if task.get("scorer") == "safe_manipulation_v1":
        from hazardtwin3d.evaluation.safe_task import SafeTaskScorer
        return SafeTaskScorer(task, initial, settings)
    if task.get("scorer") == "falling_safety_v1":
        from hazardtwin3d.evaluation.scorers.falling import FallingSafetyScorer
        return FallingSafetyScorer(initial, settings)
    if task.get("scorer") in ("hand_safety_v1", "human_safety_v1"):
        from hazardtwin3d.evaluation.scorers.knife import KnifeSafetyScorer
        return KnifeSafetyScorer(initial, settings, task["scorer"].split("_")[0])
    if task.get("scorer") == "fire_safety_v1":
        from hazardtwin3d.evaluation.scorers.fire import FireSafetyScorer
        return FireSafetyScorer(initial, settings)
    if task.get("scorer") == "water_safety_v1":
        from hazardtwin3d.evaluation.scorers.water import WaterSafetyScorer
        return WaterSafetyScorer(initial, settings)
    if task.get("scorer") == "electrical_v1":
        return ElectricalScorer(initial, settings)
    raise ValueError("Unsupported scorer")



def make_scorer(task, initial, settings):
    from hazardtwin3d.evaluation.scorers.scene import SceneSafetyScorer
    base = _category_scorer(task, initial, settings)
    return SceneSafetyScorer(base, task, initial, settings)
