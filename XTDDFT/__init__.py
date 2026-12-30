"""Core response, gradient, non-adiabatic coupling, and SOC modules for XTDDFT."""

# Running Python in a checkout finds this directory before the installed package.
# Use the same package root as the XTDDFT mapping in pyproject.toml.
if __name__ == "XTDDFT":
    from pathlib import Path as _Path

    _root = _Path(__file__).resolve().parents[1]
    if (_root / "utils" / "backend.py").is_file():
        __path__[:] = [str(_root)]
        from . import XTDDFT, utils

        __all__ = ["XTDDFT", "utils"]
