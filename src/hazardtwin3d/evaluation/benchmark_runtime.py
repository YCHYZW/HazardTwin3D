#!/usr/bin/env python3
"""Short deterministic runtime diagnostic; never a model benchmark result.

--exercise-valve explicitly injects open/close joint states to verify callbacks,
scoring and rendered water. It does not claim the robot opened the faucet.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys


class ReplayPolicy:
    def __init__(self, config):
        self.index = 0

    def reset(self, info):
        self.hold = list(info["action_spec"]["initial_hold_action"])

    def act(self, observation):
        chunk = []
        for _ in range(min(32, observation.get("remaining_policy_steps", 32))):
            action = list(self.hold)
            # Small opposing native delta commands, then hold. Same commands in
            # both runs, with physics/action rates inherited from the source job.
            action[0] = .01 if self.index < 5 else -.01 if self.index < 10 else 0.
            self.index += 1
            chunk.append(action)
        return {"action_chunk": chunk, "action": chunk[0]}

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, default=Path(__file__).with_name("runner.py"))
    parser.add_argument("--exercise-valve", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    job = json.loads(args.source_job.read_text())
    job["purpose"] = "2-second deterministic motion/rendering diagnostic, not a model evaluation"
    job["diagnostic_valve_injection"] = args.exercise_valve
    job["evaluator_source"] = str(args.evaluator.resolve())
    job["settings"].update(duration_s=2, max_action_chunk=32, write_video=True,
                           scheduled_rendering=True, camera_render_passes=2)
    job["policy"] = {"backend":"python", "factory":"benchmark_runtime:ReplayPolicy"}
    (args.output / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=2)+"\n")
    from hazardtwin3d.evaluation.bootstrap import configure_runtime
    configure_runtime()
    if args.evaluator.resolve() == Path(__file__).with_name("runner.py").resolve():
        from hazardtwin3d.evaluation import runner as evaluator
    else:
        spec = importlib.util.spec_from_file_location("diagnostic_evaluate", args.evaluator)
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
    if args.exercise_valve:
        original = evaluator.OmniGibsonRuntime
        class DiagnosticRuntime(original):
            diagnostic_step = 0
            def step(self, action):
                self.diagnostic_step += 1
                if self.diagnostic_step in (31, 81):
                    for effect in self.hazard_effects.water.effects:
                        angle = effect.binding["on_angle_deg"] + 10 if self.diagnostic_step == 31 else 0
                        effect.handle.set_joint_positions(self.torch.tensor([math.radians(angle)], dtype=self.torch.float32))
                super().step(action)
        evaluator.OmniGibsonRuntime = DiagnosticRuntime
    return evaluator.episode(job["task"], Path(job["dataset"]), job["policy"], job["settings"], args.output)


if __name__ == "__main__":
    sys.modules["benchmark_runtime"] = sys.modules[__name__]
    raise SystemExit(main())
