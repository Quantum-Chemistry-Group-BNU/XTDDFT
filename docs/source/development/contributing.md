# Contributing & Testing

Contributions to XTDDFT (bug fixes, new methods, benchmarks, and documentation improvements) are welcome via pull requests on [GitHub](https://github.com/Quantum-Chemistry-Group-BNU/XTDDFT).

## Development Environment

Install XTDDFT in editable mode together with the test and documentation extras:

```bash
pip install -e ".[test,docs]"
```

## Running the Test Suite

The test suite lives in `system_tests/` (configured via `[tool.pytest.ini_options]` in `pyproject.toml`). By default, `conftest.py` forces the CPU backend for reproducible local and CI runs.

```bash
# Push and pull request checks. Add critical regressions to .github/ci-tests.txt.
python -m pytest -q @.github/ci-tests.txt -m "not slow and not gpu"

# Extended CPU suite via Actions > Tests > Run workflow
python -m pytest -q system_tests -m "not slow and not gpu"

# Run a targeted test file
python -m pytest -q system_tests/test_soc_si.py system_tests/test_meci.py

# Include numerical finite-difference verification tests
python -m pytest -q system_tests -m "not gpu"

# Run GPU tests on a CUDA machine with CuPy + GPU4PySCF
python -m pytest -q system_tests -m "gpu"
```

Registered pytest markers:

- `slow`: Numerical finite-difference gradient and NAC verification tests.
- `gpu`: Requires CuPy, GPU4PySCF, and an available CUDA device.

## Coding & Docstring Guidelines

- **NumPy-style docstrings**: All public classes, functions, and methods in `XTDDFT/` and `utils/` should include NumPy-style docstrings (`Parameters`, `Returns`) so `sphinx-autoapi` and `sphinx.ext.napoleon` render complete API reference pages automatically.
- **Explicit state-indexing notes**: Whenever adding a method that accepts state indices, document clearly whether `0` is the reference ground state (physical labeling) or the first excited root (0-based array indexing), or whether `1` is the first excited root (1-based indexing).
- **Keep backend code clean**: Use helpers from `XTDDFT.utils.backend` (`set_backend`, `asnumpy`, `asarray`, `contract`) rather than importing `cupy` unconditionally at module import time.
- **Documentation & translations**: After editing English docs under `docs/source/`, run `make update-po` and `make all` in `docs/` to verify both English and Chinese builds cleanly.
