"""Compatibility import for existing jobs. Implementation: hazardtwin3d.evaluation.scorers.falling."""
import importlib
import sys

_module = importlib.import_module("hazardtwin3d.evaluation.scorers.falling")
sys.modules[__name__] = _module
