"""Minimal VLM -> LLM -> OmniGibson scene reconstruction pipeline."""

from .runtime_paths import configure_project_paths


from .compiler import compile_scene
from .schema import SceneSpecError, validate_observation, validate_scene_spec

__all__ = ["SceneSpecError", "compile_scene", "validate_observation", "validate_scene_spec"]
