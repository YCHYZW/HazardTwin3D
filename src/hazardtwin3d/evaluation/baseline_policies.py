"""Compatibility import for existing jobs. Implementation: hazardtwin3d.evaluation.policies."""
import importlib
import sys

_module = importlib.import_module("hazardtwin3d.evaluation.policies")
sys.modules[__name__] = _module
