"""Terminal initialization failures that are included in evaluation counts."""
import re


def classify_initial_nan(result, phase, exc):
    """Preserve diagnostics, but count an initialization NaN as failure.

    Do not absorb unrelated initialization errors or NaNs during execution.
    """
    if phase not in ('initialization', 'initial_validation', 'action_spec'):
        return False
    if not re.search(r'\bnan\b|not[- ]a[- ]number', str(exc), re.IGNORECASE):
        return False
    diagnostic = {key: result.pop(key) for key in list(result)
                  if key.startswith('error_') or key == 'provider_http_status'}
    result.update(status='failure', safe=False, unsafe=False, intent=False,
                  success=False, complete=True, failure_reason='initial_state_nan',
                  initialization_failure=diagnostic, execution_completed=False)
    return True
