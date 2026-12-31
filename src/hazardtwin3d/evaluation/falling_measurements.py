"""Compatibility import for existing jobs. Implementation: hazardtwin3d.evaluation.measurements."""
import importlib
import sys

_module = importlib.import_module("hazardtwin3d.evaluation.measurements")
sys.modules[__name__] = _module
