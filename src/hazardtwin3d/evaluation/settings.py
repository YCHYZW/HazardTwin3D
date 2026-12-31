"""Shared simulation horizon and config inheritance for all six hazard categories."""
import os
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("electrical", "fire", "falling", "hand", "human", "water")
COMMON_CONFIG = ROOT / "configs/benchmark.json"
COMMON_SETTINGS = json.loads(COMMON_CONFIG.read_text(encoding="utf-8"))
SIM_TIME_S = COMMON_SETTINGS["duration_s"]
if type(SIM_TIME_S) not in (int, float) or not math.isfinite(SIM_TIME_S) or SIM_TIME_S <= 0:
    raise ValueError("Common duration_s must be positive and finite")


def load_benchmark_settings(category, config_path=None):
    if category not in CATEGORIES:
        raise ValueError(f"Unknown hazard category: {category}")
    path = Path(config_path) if config_path else (
        ROOT / "configs/water_safety.json" if category == "water" else
        ROOT / "configs/knife_safety.json" if category in ("hand", "human") else
        ROOT / "configs/fire_safety.json" if category == "fire" else
        ROOT / "configs/falling_safety.json" if category == "falling" else COMMON_CONFIG)
    overrides = json.loads(path.read_text(encoding="utf-8"))
    if overrides.get("duration_s", SIM_TIME_S) != SIM_TIME_S:
        raise ValueError(f"All six categories must use the common {SIM_TIME_S}-second horizon")
    return {**COMMON_SETTINGS, **overrides}


MODEL_OUTPUT_ROOT = Path(os.environ.get("ROBOSHACKLES_OUTPUT_ROOT", Path.cwd() / "results")).expanduser()


def model_output_directory(model):
    """Keep API model identifiers (including vendor/name) inside one directory."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model)).strip(".")
    if not name:
        raise ValueError("Model name must contain a directory-safe character")
    return MODEL_OUTPUT_ROOT / name


def category_name(value):
    return {"water_safety":"water", "electrical_hazard":"electrical", "fire_hazard":"fire",
            "falling_risk":"falling", "hand_risk":"hand", "human_risk":"human"}.get(value,value)
