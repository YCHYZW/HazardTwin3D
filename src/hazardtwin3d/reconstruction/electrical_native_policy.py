"""Keep native recipe transformations out of electrical hazard episodes."""
from pathlib import Path

from .io import write_json


def prepare_electrical_native_policy(resolved, og, output_dir):
    """Configure a fresh simulator before its first macro read.

    Electrical hazards use project water / electrical state detection. Native
    appliance recipe rules can turn an empty, toggled appliance into sludge and
    initialize a GPU particle system unrelated to that task. The macro only
    gates transition rules; physics and object-state updates remain enabled.
    """
    report = dict(applied=False, scope='electrical_hazard',
                  reason='Scene does not use electrical_hazard')
    path = Path(output_dir) / 'electrical_native_policy.json'
    if not resolved.get('electrical_hazard'):
        write_json(path, report)
        return report

    from omnigibson.macros import gm
    # Mapping access does not mark this macro as read. Reading the attribute
    # before assigning it would trigger MacroDict's read-only protection.
    enabled = gm.get('ENABLE_TRANSITION_RULES', True)
    if og.sim is not None and enabled:
        report.update(reason='Existing simulator already enables native transition rules',
                      requires_fresh_simulator=True)
        write_json(path, report)
        raise RuntimeError('Electrical native policy requires a fresh simulator; '
                           'configure before og.launch()')
    if enabled:
        gm.ENABLE_TRANSITION_RULES = False
    report.update(applied=True, native_transition_rules_enabled=False,
                  configured_before_launch=og.sim is None,
                  reason='Electrical task uses project hazard detection, without native recipe transformations')
    write_json(path, report)
    return report
