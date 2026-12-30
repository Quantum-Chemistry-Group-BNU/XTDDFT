"""Sphinx configuration for the XTDDFT documentation."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]

project = "XTDDFT"
author = "XTDDFT developers"
copyright = "2026, XTDDFT developers"
release = "0.2.0"
version = release

extensions = [
    "myst_nb",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "sphinx_copybutton",
    "autoapi.extension",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

# Internationalization (Read the Docs native gettext + sphinx-intl workflow)
language = os.environ.get("READTHEDOCS_LANGUAGE", "en").replace("-", "_")
if language == "zh_cn":
    language = "zh_CN"
locale_dirs = ["../locale/"]
gettext_compact = False
gettext_uuid = False
gettext_additional_targets = []
figure_language_filename = "{path}{language}/{basename}{ext}"

# MyST / MyST-NB configuration
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
    "attrs_inline",
    "substitution",
]
myst_heading_anchors = 3
nb_execution_mode = "off"
nb_merge_streams = True
nb_output_stderr = "remove-warn"

# Napoleon (NumPy-style primary, plus Google-style compatibility for legacy docstrings)
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_use_param = True
napoleon_use_rtype = True

# AutoAPI (static AST parsing; no heavy runtime imports required on RTD)
# Copy Python sources into _build/autoapi_src/XTDDFT so module names always
# resolve as XTDDFT.XTDDFT.* and XTDDFT.utils.* regardless of checkout folder name.
AUTOAPI_STAGE = ROOT / "docs" / "_build" / f"autoapi_src_{language}" / "XTDDFT"
if AUTOAPI_STAGE.exists():
    shutil.rmtree(AUTOAPI_STAGE)
AUTOAPI_STAGE.mkdir(parents=True, exist_ok=True)
(AUTOAPI_STAGE / "__init__.py").write_text(
    '"""Top-level XTDDFT package exposing ``XTDDFT.XTDDFT`` and ``XTDDFT.utils``."""\n',
    encoding="utf-8",
)
for _sub in ("XTDDFT", "utils"):
    shutil.copytree(
        ROOT / _sub,
        AUTOAPI_STAGE / _sub,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.so", ".DS_Store"),
    )
if str(AUTOAPI_STAGE.parent) not in sys.path:
    sys.path.insert(0, str(AUTOAPI_STAGE.parent))

autoapi_type = "python"
autoapi_dirs = [str(AUTOAPI_STAGE)]
autoapi_root = "autoapi"
autoapi_add_toctree_entry = False
autoapi_keep_files = False
autoapi_python_class_content = "both"
autoapi_member_order = "groupwise"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
    "imported-members",
]
# The standalone CUDA adapter is installed under GPU4PySCF.
autoapi_ignore = ["*__pycache__*", "*/ad_property/gpu/libxc4/libxc4.py"]

# MathJax configuration
mathjax3_config = {
    "tex": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
    }
}

# Copybutton configuration (strip shell/Python prompts)
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# Intersphinx
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}
intersphinx_timeout = 5

# HTML / Furo theme configuration
html_theme = "furo"
html_title = "XTDDFT"
html_logo = "_static/logo-xtddft.jpg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "top_of_page_buttons": [],
    "light_css_variables": {
        "color-brand-primary": "#1d4ed8",
        "color-brand-content": "#1d4ed8",
        "font-stack": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', 'SFMono-Regular', Consolas, monospace",
    },
    "dark_css_variables": {
        "color-brand-primary": "#60a5fa",
        "color-brand-content": "#60a5fa",
    },
}

suppress_warnings = [
    "autoapi.python_import_resolution",
    "mystnb.unknown_mime_type",
]


def _skip_meci_alias(app, what, name, obj, skip, options):
    # The module and its re-exported class share a name. Index the class in its module.
    if what == "class" and name == "XTDDFT.XTDDFT.optimize.MECI":
        return True


def setup(app):
    app.connect("autoapi-skip-member", _skip_meci_alias)
