"""Read LIBERO controller metadata using only the Python standard library."""
import hashlib
import json
import math
from pathlib import Path


def load_contract(root, controller_path=None):
    path = Path(controller_path) if controller_path else Path(root) / 'third_party/robosuite-1.4/robosuite/controllers/config/osc_pose.json'
    data = json.loads(path.read_text())
    if data.get('type') != 'OSC_POSE' or data.get('control_delta') is not True or data.get('impedance_mode') != 'fixed':
        raise ValueError('Requires fixed-impedance delta OSC_POSE source contract')
    result = {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    for key in ('input_min', 'input_max', 'output_min', 'output_max'):
        value = data[key]
        values = value if isinstance(value, list) else [value] * 6
        if len(values) != 6 or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError('Controller limits must contain six finite numbers')
        result[key] = [float(v) for v in values]
    for prefix in ('input', 'output'):
        if any(hi <= lo for lo, hi in zip(result[prefix+'_min'], result[prefix+'_max'])):
            raise ValueError('Invalid controller intervals')
    return result
