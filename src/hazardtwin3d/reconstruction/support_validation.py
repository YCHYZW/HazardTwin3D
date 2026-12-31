"""Shared support tolerance and continuous observation, independent of hazard type."""
import json
import math
from pathlib import Path

from .io import write_json
from .stove_controls import stove_control_report

GEOMETRIC_TOLERANCE_M = .003
GEOMETRIC_SPEED_M_S = .01
GEOMETRIC_ANGULAR_SPEED_RAD_S = .1


def apply_support_tolerance(check, enabled=False):
    """Relax missing contact only; runtime must also require a stable window."""
    check['acceptance_basis'] = 'native_contact' if check['passed'] else None
    if not enabled or check.get('failure_reason') != 'missing_native_contact':
        return check
    gap = check.get('gap_m')
    if gap is None and check.get('surface_z_m') is not None:
        gap = check['actual_bottom_m'] - check['surface_z_m']
    speed, angular = check.get('speed_m_s'), check.get('angular_speed_rad_s')
    if all(v is not None and math.isfinite(v) for v in (gap, speed, angular)):
        if (abs(gap) <= GEOMETRIC_TOLERANCE_M + 1e-9
                and 0 <= speed <= GEOMETRIC_SPEED_M_S
                and 0 <= angular <= GEOMETRIC_ANGULAR_SPEED_RAD_S):
            check.update(passed=True, failure_reason=None, gap_m=gap,
                         acceptance_basis='stable_geometry_within_tolerance')
    return check


class SupportWindow:
    def __init__(self, required_steps=10):
        if required_steps < 1:
            raise ValueError('Support window must contain at least one step')
        self.required_steps = required_steps
        self.stable_steps = 0
        self.identities = None

    def observe(self, report):
        identities = frozenset((c['object_id'], c['support_id']) for c in report['checks'])
        if identities != self.identities:
            self.stable_steps = 0
            self.identities = identities
        passed = report['passed'] and bool(identities) and all(c['passed'] for c in report['checks'])
        self.stable_steps = self.stable_steps + 1 if passed else 0
        return self.stable_steps >= self.required_steps

    def result(self, report, steps):
        passed = bool(report['checks']) and report['passed'] and self.stable_steps >= self.required_steps
        return {**report, 'passed': passed, 'stable_steps': self.stable_steps,
                'required_stable_steps': self.required_steps, 'settle_steps': steps,
                'failure_reason': None if passed else 'insufficient_stable_support_window'}


class SupportMonitor:
    """Observe every physics step, including later camera warmup steps."""
    def __init__(self, checkers, output_dir, bindings=(), simulation_time=None,
                 required_stable_steps=10):
        self.checkers = checkers
        self.windows = {name: SupportWindow(required_stable_steps) for name in checkers}
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bindings = bindings
        self.simulation_time = simulation_time
        self.steps = 0
        self.reports = {}
        for name in checkers:
            (self.output_dir / f'{name}_support_trace.jsonl').write_text('')
        (self.output_dir / 'stove_state_trace.jsonl').write_text('')

    @property
    def ready(self):
        return len(self.reports) == len(self.checkers) and all(r['passed'] for r in self.reports.values())

    def _trace(self, path, record):
        with (self.output_dir / path).open('a') as handle:
            handle.write(json.dumps(record) + '\n')

    def restart_window(self):
        """State-restoring control tests invalidate earlier observation continuity."""
        self.windows = {name: SupportWindow(window.required_steps) for name, window in self.windows.items()}
        self.reports = {}

    def advance(self, step, hold_robot, follow_contents):
        hold_robot()
        step()
        self.steps += 1
        time_s = self.simulation_time() if self.simulation_time else None
        controls = stove_control_report(self.bindings)
        for control, (_, knob, _) in zip(controls, self.bindings):
            control['joint_velocity_rad_s'] = [float(v) for v in knob.get_joint_velocities()]
            control['contacts'] = [[str(c.body0), str(c.body1)] for c in knob.contact_list()]
        self._trace('stove_state_trace.jsonl', {'step': self.steps, 'time_s': time_s, 'controls': controls})
        if any(c['toggled_on'] for c in controls):
            failed = next(c for c in controls if c['toggled_on'])
            raise RuntimeError(f"Stove {failed['stove_id']} unexpectedly turned ON while settling; "
                               'see stove_state_trace.jsonl and replan knob clearance')
        for name, checker in self.checkers.items():
            report = checker()
            self.windows[name].observe(report)
            result = self.windows[name].result(report, self.steps)
            self.reports[name] = result
            write_json(self.output_dir / f'{name}_support_settled.json', result)
            self._trace(f'{name}_support_trace.jsonl',
                        {'step': self.steps, 'time_s': time_s, **result})
        # Read contact/velocity before any visual-content pose writes.
        follow_contents()

    def require_ready(self):
        if not self.ready:
            raise RuntimeError('Declared supports failed continuous stability validation: ' + str(self.reports))


def settle_supports(monitor, step, hold_robot, follow_contents, min_steps=30,
                    max_extra_steps=120, failure_prefix='Declared supports remained unstable: '):
    if min_steps < 1 or max_extra_steps < 0:
        raise ValueError('Settling requires positive minimum and nonnegative extension')
    for index in range(min_steps + max_extra_steps):
        monitor.advance(step, hold_robot, follow_contents)
        if index + 1 >= min_steps and monitor.ready:
            return monitor.reports
    raise RuntimeError(failure_prefix + str(monitor.reports))
