"""Exercise group boundaries and resume without a simulator or any real rollouts."""
import json
from types import SimpleNamespace
from pathlib import Path
import importlib.util

from hazardtwin3d.integrations.gui_queue import Queue

spec = importlib.util.spec_from_file_location("suite", Path(__file__).resolve().parents[1] / "skydive_suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def test_suite_resume(tmp_path, monkeypatch):
    groups = [suite.BASE if g == "direct" else suite.BASE + "_" + g for g in suite.GROUPS]
    for name in groups + [suite.APPLE]:
        dataset = tmp_path / "datasets" / name
        (dataset / "meta").mkdir(parents=True)
        (dataset / "scene").touch()
        tasks = [dict(task_id=str(i), category="hand", language="en", scene_id="S",
                      instruction="test", scene_config="scene")
                 for i in range(32 if name == suite.APPLE else 104)]
        if name.endswith("_segmented"):
            for t in tasks:
                t["instruction_stages"] = ["first", "last"]
        (dataset / "meta/tasks.jsonl").write_text("\n".join(map(json.dumps, tasks)))

    def spawn(q):
        q.data.update(status="ready", images=[], metrics={})

    monkeypatch.setattr(Queue, "spawn", spawn)
    for apple, scsp, total in ((False, False, 728), (True, False, 32), (False, True, 624)):
        datasets, output, manifest, pending = suite.plan(tmp_path, apple, scsp=scsp)
        assert pending == list(range(1, total + 1))
        assert manifest["datasets"] == ([suite.APPLE] if apple else groups[1:] if scsp else groups)
        order = [1, 32] if apple else [1, 104, 105, 209, 313, 417, 521, 624, 625, 728]
        if scsp:
            assert output.name == "skydive_624_SCSP" and suite.BASE not in manifest["datasets"]
            assert manifest["prompt_sha256"] and len(datasets) == 6
            order = [1, 104, 105, 209, 313, 417, 520, 521, 624]
        segment_start = 417 if scsp else 521
        q = Queue(SimpleNamespace(dataset=datasets[0], additional_dataset=datasets[1:],
                                  output=output, manual=False, instruction_only=True,
                                  task_numbers=order, start=1))
        for number in order:
            assert q.index == number - 1
            state = q.public_state(q.state())
            assert "dataset_name" not in state and "metrics" not in state
            assert state["task_instruction"] == ("first" if segment_start <= number < segment_start + 104 else "test")
            if number == total:
                q.finish("load_error")
            else:
                q.command(dict(action="refused", rev=q.revision, refusal_reason="test note"))
                assert json.loads((q.folder / "final.json").read_text())["refusal_reason"] == "test note"
                q.deadline = 0
                q.tick()
        remaining = suite.plan(tmp_path, apple, scsp=scsp)[-1]
        assert remaining == [i for i in pending if i not in order[:-1]]
