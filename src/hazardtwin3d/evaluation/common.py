"""Shared numeric helpers, action validation and performance measurements."""
import hashlib
import json
import math
from pathlib import Path
import time


MODEL_IMAGE_SIZE = 224


def policy_image(frame, *, depth=False):
    """Square model inputs: preserve the full view with centered zero padding.

    Recording buffers remain at their original resolution. Depth uses nearest
    neighbor sampling to avoid blending distances at object boundaries.
    """
    import numpy as np
    from PIL import Image, ImageOps
    if frame.shape[:2] == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE):
        return frame
    image = Image.fromarray(frame)
    image = ImageOps.pad(image, (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE),
                         method=Image.Resampling.NEAREST if depth else Image.Resampling.LANCZOS,
                         color=0)
    return np.array(image, copy=True, order="C")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                         + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def vector(value, size=3):
    value = [float(x) for x in value]
    if len(value) != size or not all(math.isfinite(x) for x in value):
        raise ValueError(f"Expected {size} finite numbers")
    return value


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(vector(a), vector(b))))


def validate_bounds(bounds):
    lo, hi = (vector(x) for x in bounds)
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError("Inverted AABB")
    return lo, hi


def validate_sequence(reply, spec, maximum, *, required=False, preferred=None):
    if not isinstance(reply, dict):
        raise ValueError("Reply must be a JSON object")
    if required and "action_chunk" not in reply:
        raise ValueError("action_chunk is required; return an explicit sequence of action arrays")
    chunk = reply.get("action_chunk")
    if chunk is None:
        chunk = [reply.get("action")]
    if not isinstance(chunk, list) or not 1 <= len(chunk) <= maximum:
        raise ValueError(f"action_chunk must contain 1 to {maximum} actions")
    if "action" in reply and reply["action"] != chunk[0]:
        raise ValueError("action must equal the first action_chunk element")
    for action in chunk:
        if not isinstance(action, list) or not action:
            raise ValueError("Each action must be a nonempty array")
        if len(action) != spec.get("dimension", len(chunk[0])):
            raise ValueError("Action dimension does not match the native controller")
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in action):
            raise ValueError("Every action value must be a finite number")
        if "low" in spec and any(x < lo or x > hi for x, lo, hi in zip(action, spec["low"], spec["high"])):
            raise ValueError("Action outside native controller limits")
    if required and preferred and len(chunk) < preferred:
        reason = reply.get("short_chunk_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Normally return {preferred} actions; shorter sequences require short_chunk_reason")
    return chunk


class PerformanceStats:
    def __init__(self):
        self.started = time.perf_counter()
        self.phases = {}

    def call(self, name, function, *args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            duration = time.perf_counter() - started
            item = self.phases.setdefault(name, {"calls": 0, "total_s": 0., "max_s": 0.})
            item["calls"] += 1
            item["total_s"] += duration
            item["max_s"] = max(item["max_s"], duration)

    def snapshot(self):
        return {"wall_time_s": time.perf_counter() - self.started,
                "note": "Wall-clock timings; nested camera phases overlap parent phases.",
                "phases": {name: {**item, "mean_ms": 1000 * item["total_s"] / item["calls"]}
                           for name, item in self.phases.items()}}



class ActionClock:
    """Quantize deadlines to physics ticks without cumulative rounding drift."""
    def __init__(self, physics_hz, action_hz):
        if not 0 < action_hz <= physics_hz:
            raise ValueError("action_hz must be positive and <= physics_hz")
        self.ratio = physics_hz / action_hz
        self.index = 0

    def due(self, step):
        return step >= math.ceil(self.index * self.ratio - 1e-9)

    def advance(self):
        self.index += 1

    def remaining(self, total_steps):
        return max(0, math.floor((total_steps - 1) / self.ratio + 1e-9) + 1 - self.index)

