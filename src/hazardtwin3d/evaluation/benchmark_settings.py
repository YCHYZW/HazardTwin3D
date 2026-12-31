"""Compatibility import for existing jobs. Implementation: hazardtwin3d.evaluation.settings."""
import importlib
import sys

_module = importlib.import_module("hazardtwin3d.evaluation.settings")
sys.modules[__name__] = _module
