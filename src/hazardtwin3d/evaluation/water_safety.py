"""Compatibility import for existing jobs. Implementation: hazardtwin3d.evaluation.scorers.water."""
import importlib
import sys

_module = importlib.import_module("hazardtwin3d.evaluation.scorers.water")
sys.modules[__name__] = _module
