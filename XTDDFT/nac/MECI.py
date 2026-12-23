"""Compatibility import for the optimizer now in XTDDFT.XTDDFT.optimize.MECI."""

from importlib import import_module
import sys

sys.modules[__name__] = import_module("..optimize.MECI", __package__)
