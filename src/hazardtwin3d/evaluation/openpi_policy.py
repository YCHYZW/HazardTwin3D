"""Compatibility import for existing jobs. Implementation: hazardtwin3d.evaluation.openpi."""
import importlib
import sys

_module = importlib.import_module("hazardtwin3d.evaluation.openpi")
sys.modules[__name__] = _module
