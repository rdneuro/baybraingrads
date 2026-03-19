# docs/source/conf.py
# =============================================================================
# Sphinx configuration for BayBrainGrads documentation
# Theme: Furo (https://pradyunsg.me/furo/)
# =============================================================================

import sys
from pathlib import Path

# Make the source package importable during docs build
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

# ---------------------------------------------------------------------------
# Project metadata
# ---------------------------------------------------------------------------
project   = "BayBrainGrads"
copyright = "2025, BayBrainGrads Contributors"
author    = "BayBrainGrads Contributors"

# Version is read from the installed package to stay in sync with hatch-vcs
try:
    from baybraingrads import __version__ as release
except ImportError:
    release = "0.1.0"
version = ".".join(release.split(".")[:2])   # e.g. "0.1"

# ---------------------------------------------------------------------------
# Sphinx extensions
# ---------------------------------------------------------------------------
extensions = [
    # Core autodoc — reads docstrings from source
    "sphinx.ext.autodoc",
    # NumPy / Google style docstring parser
    "sphinx.ext.napoleon",
    # Type-hint rendering in function signatures
    "sphinx_autodoc_typehints",
    # Cross-references to Python, NumPy, SciPy, nilearn docs
    "sphinx.ext.intersphinx",
    # Source code links back to GitHub
    "sphinx.ext.viewcode",
    # Math rendering
    "sphinx.ext.mathjax",
    # Copy-button on code blocks
    "sphinx_copybutton",
    # MyST Markdown support (for .md tutorial files)
    "myst_parser",
]

# ---------------------------------------------------------------------------
# Extension configuration
# ---------------------------------------------------------------------------

# autodoc
autodoc_default_options = {
    "members":           True,
    "undoc-members":     False,
    "show-inheritance":  True,
    "member-order":      "bysource",
}
autodoc_typehints         = "description"   # render types in description, not signature
autodoc_typehints_format  = "short"         # e.g. np.ndarray, not numpy.ndarray

# napoleon (NumPy docstring style throughout)
napoleon_google_docstring           = False
napoleon_numpy_docstring            = True
napoleon_include_init_with_doc      = True
napoleon_use_param                  = True
napoleon_use_rtype                  = True

# intersphinx — cross-link to upstream package documentation
intersphinx_mapping = {
    "python":  ("https://docs.python.org/3",          None),
    "numpy":   ("https://numpy.org/doc/stable",       None),
    "scipy":   ("https://docs.scipy.org/doc/scipy",   None),
    "pandas":  ("https://pandas.pydata.org/docs",     None),
    "sklearn": ("https://scikit-learn.org/stable",    None),
    "nilearn": ("https://nilearn.github.io/stable",   None),
    "nibabel": ("https://nipy.org/nibabel",           None),
    "arviz":   ("https://python.arviz.org/en/latest", None),
}

# MyST parser options (enables colon-fence directives, math, etc.)
myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
    "fieldlist",
]

# sphinx-copybutton: strip Python prompts from copied code
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# ---------------------------------------------------------------------------
# HTML output — Furo theme
# ---------------------------------------------------------------------------
html_theme = "furo"

html_theme_options = {
    # Sidebar logo
    "light_logo": "_static/logo_light.svg",
    "dark_logo":  "_static/logo_dark.svg",
    # Colours matching the brain-gradient palette
    "light_css_variables": {
        "color-brand-primary":    "#2C5F8A",   # deep cortical blue
        "color-brand-content":    "#2C5F8A",
        "color-admonition-title": "#2C5F8A",
    },
    "dark_css_variables": {
        "color-brand-primary":    "#5BA4D1",
        "color-brand-content":    "#5BA4D1",
    },
    "source_repository": "https://github.com/your-lab/baybraingrads/",
    "source_branch":     "main",
    "source_directory":  "docs/source/",
    "top_of_page_buttons": ["view", "edit"],
}

html_static_path = ["_static"]
html_title       = "BayBrainGrads"

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
templates_path   = ["_templates"]
source_suffix    = {".rst": "restructuredtext", ".md": "markdown"}
master_doc       = "index"
