"""
baybraingrads.viz
================
Pillar 9 — Publication-Quality Visualisation

A unified visualisation supermodule for BayBrainGrads, delivering figures at
Nature Neuroscience / Brain / Science journal quality.  Every public function
returns a ``(fig, axes)`` tuple that is immediately composable and saveable::

    fig.savefig("figure.pdf", dpi=300, bbox_inches="tight")

Plot families
-------------
**Brain surface maps**
    Surface renderings of gradient components, normative Z-score deviation
    maps, SHAP weight maps, SC-FC coupling profiles, and hub classification
    maps via nilearn / surfplot.

**Gradient space**
    2D and 3D scatter plots in gradient space coloured by Yeo-7 network
    membership, scree / variance-explained curves, and pairwise gradient
    matrices.

**Network-level polar / radar**
    Radar charts of per-network gradient profiles with a stylised brain
    silhouette inset at the centre — a distinctive, Nature-ready figure type.

**Connectivity & SC-FC coupling**
    Symmetric matrix heatmaps, per-region coupling scatter plots coloured by
    gradient position, and gradient–coupling relationship curves.

**Normative deviation**
    Z-score violin plots per network, group-level deviation prevalence brain
    maps, and individual-subject deviation fingerprint charts.

**Bayesian inference**
    Forest plots of posterior network differences, Bayesian regression plots
    with 89 % HDI shading, posterior predictive checks, PSIS-LOO model
    comparison, and MCMC diagnostic dashboards (Rhat / ESS).

**Graph theory**
    Hub-classification cartography wheel (circular layout, Guimerà–Amaral
    quadrants), participation-coefficient vs. module-degree z-score scatter,
    chord/arc connectome diagrams, and Sankey hub-flow charts.

**Machine learning**
    SHAP beeswarm plots, SHAP brain maps, UMAP embeddings coloured by
    clinical variables, nested-CV performance distributions, and permutation
    null distributions.

**Hippocampal**
    Unfolded hippocampus flatmaps with gradient overlay, AP–PD axis strip
    plots, and joint cortico-hippocampal scatter diagrams.

**Composite figures**
    Multi-panel overview figures in the style of Nature Neuroscience, ready
    for submission without further modification.

Design principles
-----------------
* :func:`set_publication_style` installs the library-wide ``rcParams`` that
  match the aesthetics of high-impact journals (thin axes, minimal grid, clean
  Arial-family fonts, 300 DPI defaults).
* All colour palettes match canonical HCP / Yeo atlas assignments so that
  figures are directly comparable with published literature.
* Optional dependencies (nilearn, surfplot, pyvista, fury, shap, umap-learn,
  networkx, igraph, arviz, scienceplots) are imported *lazily*: missing
  packages raise ``ImportError`` only when the specific function that needs
  them is called, keeping import overhead near zero.
* All coordinate arrays and statistical values are expected in the same units
  and data-structure format produced by the other BayBrainGrads pillars, so
  no format conversions are required in user code.

Quick-start
-----------
>>> import baybraingrads as bbg
>>> bbg.viz.set_publication_style()
>>>
>>> # Gradient brain map — G1 component
>>> fig, axes = bbg.viz.plot_gradient_brain(gradient_result, component=0)
>>> fig.savefig("gradient_G1.pdf", dpi=300, bbox_inches="tight")
>>>
>>> # Polar network profile with brain centre
>>> fig, ax = bbg.viz.plot_network_polar_brain(gradient_result, parcellation)
>>> fig.savefig("Figure2_network_polar.pdf", dpi=300, bbox_inches="tight")
>>>
>>> # Nature-style gradient overview (full Figure 1)
>>> fig = bbg.viz.figure_gradient_overview(
...     group_result, individual_results, parcellation
... )
>>> fig.savefig("Figure1_overview.pdf", dpi=300, bbox_inches="tight")

References
----------
Margulies et al. (2016) PNAS 113:12574-12579
Vos de Wael et al. (2020) Commun Biol 3:103
Guimerà & Amaral (2005) Nature 433:895-900
McElreath (2020) Statistical Rethinking, 2nd ed.
Lundberg & Lee (2017) NeurIPS (SHAP)
McInnes et al. (2018) JOSS (UMAP)
"""

from __future__ import annotations

import contextlib
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
    TwoSlopeNorm,
)
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.stats import gaussian_kde, spearmanr

# ─────────────────────────────────────────────────────────────────────────────
# Lazy-import helpers for optional dependencies
# ─────────────────────────────────────────────────────────────────────────────

def _try_import(name: str, install_hint: str = ""):
    """Return module or None; warnings emitted at call sites."""
    try:
        import importlib
        return importlib.import_module(name)
    except ImportError:
        return None


def _require(module_name: str, install: str) -> Any:
    """Import or raise a helpful ImportError."""
    mod = _try_import(module_name)
    if mod is None:
        raise ImportError(
            f"'{module_name}' is required for this plot.\n"
            f"  Install: {install}"
        )
    return mod


# ─────────────────────────────────────────────────────────────────────────────
# ██  CONSTANTS & COLOUR PALETTES
# ─────────────────────────────────────────────────────────────────────────────

# Canonical Yeo-7 network colours (from the HCP / Yeo2011 atlas)
YEO7_COLORS: Dict[int, str] = {
    1: "#7b2182",   # Visual                (purple)
    2: "#1669a2",   # SomatoMotor           (blue)
    3: "#22a779",   # DorsalAttention       (green)
    4: "#e45a23",   # SalVentAttention      (orange)
    5: "#b8cca0",   # Limbic                (pale green)
    6: "#e8cf45",   # FrontoParietal        (yellow)
    7: "#cd3d22",   # Default Mode Network  (red)
}

YEO7_NAMES: Dict[int, str] = {
    1: "Visual",
    2: "SomMot",
    3: "DorsAttn",
    4: "SalVentAttn",
    5: "Limbic",
    6: "FrontPar",
    7: "Default",
}

YEO7_NAMES_LONG: Dict[int, str] = {
    1: "Visual",
    2: "Somatomotor",
    3: "Dorsal Attention",
    4: "Salience / Ventral Attention",
    5: "Limbic",
    6: "Frontoparietal",
    7: "Default Mode",
}

# Clinical group palette  (ICU = warm coral, Control = cool slate)
CLINICAL_PALETTE = {
    "ICU":     "#d64c2b",
    "Control": "#3a6fa0",
    "Healthy": "#3a6fa0",
    "Patient": "#d64c2b",
}

# Gradient-specific diverging colour maps
# G1 (unimodal ↔ transmodal): blue → white → red
_G1_CMAP = LinearSegmentedColormap.from_list(
    "bbg_G1", ["#1b4f8a", "#5f9ec9", "#f7f7f7", "#e07c5a", "#8b2500"], N=512
)
# G2 (sensory ↔ association): teal → white → purple
_G2_CMAP = LinearSegmentedColormap.from_list(
    "bbg_G2", ["#005f5f", "#47b6b1", "#f7f7f7", "#b085c2", "#4b0082"], N=512
)
# G3 (task-positive ↔ DMN/subcortical): gold → white → forest-green
_G3_CMAP = LinearSegmentedColormap.from_list(
    "bbg_G3", ["#7c4e00", "#e8a929", "#f7f7f7", "#4caf82", "#003322"], N=512
)

GRADIENT_CMAPS = {0: _G1_CMAP, 1: _G2_CMAP, 2: _G3_CMAP}

# Normalised deviation colour map (for Z-score / normative maps)
_ZMAP_CMAP = LinearSegmentedColormap.from_list(
    "bbg_zmap", ["#0a3a78", "#3a7fc1", "#f0f0f0", "#d64c2b", "#6b0b00"], N=512
)

# ─────────────────────────────────────────────────────────────────────────────
# ██  MATPLOTLIB STYLE MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

#: rcParams dictionary that approximates Nature Neuroscience / Brain aesthetics.
BBG_RCPARAMS: Dict[str, Any] = {
    # Font
    "font.family":          "sans-serif",
    "font.sans-serif":      ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "font.size":            8,
    "axes.titlesize":       9,
    "axes.labelsize":       8,
    "xtick.labelsize":      7,
    "ytick.labelsize":      7,
    "legend.fontsize":      7,
    "figure.titlesize":     10,
    # Lines
    "axes.linewidth":       0.8,
    "xtick.major.width":    0.8,
    "ytick.major.width":    0.8,
    "xtick.minor.width":    0.5,
    "ytick.minor.width":    0.5,
    "xtick.major.size":     3.0,
    "ytick.major.size":     3.0,
    "xtick.minor.size":     2.0,
    "ytick.minor.size":     2.0,
    "lines.linewidth":      1.2,
    "patch.linewidth":      0.6,
    # Colours
    "axes.facecolor":       "white",
    "figure.facecolor":     "white",
    "axes.edgecolor":       "#333333",
    "axes.labelcolor":      "#222222",
    "xtick.color":          "#333333",
    "ytick.color":          "#333333",
    "text.color":           "#222222",
    # Grid
    "axes.grid":            False,
    "grid.color":           "#dddddd",
    "grid.linewidth":       0.5,
    # Spines
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    # Figure
    "figure.dpi":           100,
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.02,
    # Legend
    "legend.frameon":       True,
    "legend.framealpha":    0.92,
    "legend.edgecolor":     "#cccccc",
    "legend.borderpad":     0.4,
    # Colour cycle — Yeo-7 ordered
    "axes.prop_cycle": mpl.cycler(
        color=[YEO7_COLORS[k] for k in sorted(YEO7_COLORS)]
    ),
}


def set_publication_style(dark: bool = False) -> None:
    """Install the BayBrainGrads publication-quality matplotlib style globally.

    This function modifies ``matplotlib.rcParams`` in-place to reproduce
    the aesthetic of high-impact neuroimaging journals.  It is idempotent —
    calling it multiple times has no additional effect.

    Parameters
    ----------
    dark : bool
        If ``True``, switch to a dark-background variant (suitable for
        presentations and posters; not for journal submission).

    Examples
    --------
    >>> bbg.viz.set_publication_style()
    >>> # All subsequent figures will use the journal style
    """
    params = dict(BBG_RCPARAMS)
    if dark:
        params.update({
            "axes.facecolor":  "#0d1117",
            "figure.facecolor": "#0d1117",
            "axes.edgecolor":   "#555555",
            "axes.labelcolor":  "#dddddd",
            "xtick.color":      "#aaaaaa",
            "ytick.color":      "#aaaaaa",
            "text.color":       "#dddddd",
            "grid.color":       "#333333",
        })
    # Try scienceplots for extra polish if available
    sp = _try_import("scienceplots")
    if sp is not None:
        with contextlib.suppress(Exception):
            plt.style.use(["science", "no-latex"])
    mpl.rcParams.update(params)


@contextlib.contextmanager
def publication_context(dark: bool = False):
    """Context manager that temporarily applies the publication style.

    >>> with bbg.viz.publication_context():
    ...     fig, ax = plt.subplots()
    ...     ax.plot([1, 2, 3])
    """
    with mpl.rc_context(BBG_RCPARAMS):
        yield


# ─────────────────────────────────────────────────────────────────────────────
# ██  COLOUR UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def gradient_cmap(component: int = 0, n: int = 512) -> LinearSegmentedColormap:
    """Return the canonical diverging colour map for gradient component *k*.

    Parameters
    ----------
    component : int
        Gradient component index (0 = G1, 1 = G2, 2 = G3).  Components
        above 2 fall back to a generic purple–white–orange map.
    n : int
        Number of colour levels.  Default 512 provides smooth gradients.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
    """
    if component in GRADIENT_CMAPS:
        return GRADIENT_CMAPS[component]
    return LinearSegmentedColormap.from_list(
        f"bbg_G{component+1}",
        ["#40147a", "#9a6abf", "#f7f7f7", "#e88c20", "#7c3800"], N=n
    )


def yeo_colors(
    network_assignments: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Map Yeo-7 network integer labels to RGBA colours.

    Parameters
    ----------
    network_assignments : array-like, shape (N,)
        Integer network labels, 1-indexed (1–7).
    alpha : float
        Alpha transparency.

    Returns
    -------
    np.ndarray, shape (N, 4)
        RGBA colour array, ready for scatter() ``c`` argument.
    """
    arr = np.asarray(network_assignments, dtype=int)
    rgba = np.zeros((len(arr), 4))
    for net_id, hex_col in YEO7_COLORS.items():
        mask = arr == net_id
        if mask.any():
            r, g, b = mpl.colors.to_rgb(hex_col)
            rgba[mask] = [r, g, b, alpha]
    return rgba


def _add_colorbar(
    ax: plt.Axes,
    mappable,
    label: str = "",
    orientation: str = "vertical",
    shrink: float = 0.8,
    pad: float = 0.02,
) -> mpl.colorbar.Colorbar:
    """Add a thin, publication-quality colour bar to an axes."""
    cbar = ax.figure.colorbar(
        mappable, ax=ax, label=label,
        orientation=orientation, shrink=shrink,
        pad=pad, aspect=28,
    )
    cbar.outline.set_linewidth(0.5)
    cbar.ax.tick_params(labelsize=6, length=2, width=0.5)
    return cbar


# ─────────────────────────────────────────────────────────────────────────────
# ██  BRAIN SILHOUETTE PRIMITIVES (used in polar / overview figures)
# ─────────────────────────────────────────────────────────────────────────────

# Approximate top-view brain outline, normalised to [-1, 1]
_BRAIN_OUTLINE_TOP: np.ndarray = np.array([
    [ 0.00,  0.96], [ 0.28,  0.94], [ 0.53,  0.83], [ 0.73,  0.63],
    [ 0.85,  0.38], [ 0.84,  0.08], [ 0.72, -0.18], [ 0.50, -0.30],
    [ 0.27, -0.35], [ 0.06, -0.36], [ 0.00, -0.36],
    [-0.06, -0.36], [-0.27, -0.35], [-0.50, -0.30], [-0.72, -0.18],
    [-0.84,  0.08], [-0.85,  0.38], [-0.73,  0.63], [-0.53,  0.83],
    [-0.28,  0.94], [ 0.00,  0.96],
], dtype=float)

# Approximate lateral view (left hemisphere), normalised
_BRAIN_OUTLINE_LAT: np.ndarray = np.array([
    [ 0.00,  0.95], [ 0.25,  1.00], [ 0.50,  0.98], [ 0.75,  0.85],
    [ 0.95,  0.62], [ 1.00,  0.32], [ 0.92,  0.00], [ 0.80, -0.18],
    [ 0.60, -0.28], [ 0.32, -0.30], [ 0.10, -0.22], [-0.02, -0.08],
    [-0.08,  0.12], [ 0.00,  0.95],
], dtype=float)


def _draw_brain_silhouette(
    ax: plt.Axes,
    outline: str = "top",
    scale: float = 1.0,
    center: Tuple[float, float] = (0.0, 0.0),
    facecolor: str = "#f0ece4",
    edgecolor: str = "#555555",
    lw: float = 1.0,
    zorder: int = 0,
    alpha: float = 1.0,
) -> mpatches.PathPatch:
    """Draw a simplified brain silhouette as a matplotlib PathPatch.

    Parameters
    ----------
    ax : plt.Axes
    outline : {'top', 'lateral'}
    scale, center, facecolor, edgecolor, lw, zorder, alpha : styling
    """
    verts_raw = _BRAIN_OUTLINE_TOP if outline == "top" else _BRAIN_OUTLINE_LAT
    verts = verts_raw * scale + np.array(center)

    from matplotlib.path import Path as MPath
    codes = [MPath.LINETO] * len(verts)
    codes[0] = MPath.MOVETO
    codes[-1] = MPath.CLOSEPOLY
    path = MPath(verts, codes)
    patch = mpatches.PathPatch(
        path, facecolor=facecolor, edgecolor=edgecolor,
        lw=lw, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


# ─────────────────────────────────────────────────────────────────────────────
# ██  BRAIN SURFACE MAPS
# ─────────────────────────────────────────────────────────────────────────────

def plot_gradient_brain(
    gradient_result,
    component: int = 0,
    parcellation=None,
    fsaverage: str = "fsaverage5",
    surf: str = "inflated",
    cmap: Optional[Any] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    threshold: Optional[float] = None,
    title: Optional[str] = None,
    colorbar: bool = True,
    figsize: Tuple[float, float] = (10, 4.5),
    views: List[str] = ("lateral", "medial"),
    hemi: Optional[str] = None,
    bg_on_stat: bool = True,
) -> Tuple[plt.Figure, Any]:
    """Render a gradient component map on the cortical surface.

    Uses nilearn's ``plot_surf_stat_map`` with the FreeSurfer ``fsaverage``
    sphere.  Parcellated gradient scores are expanded to vertex-level via the
    Schaefer atlas or a supplied parcellation.

    Parameters
    ----------
    gradient_result : GradientResult
        Output of :func:`~baybraingrads.gradients.compute_gradients`.
    component : int
        Gradient component to visualise (0 = G1, 1 = G2, 2 = G3).
    parcellation : ParcellationInfo, optional
        Schaefer parcellation metadata for parcel-to-vertex expansion.
        If ``None``, parcel scores are returned as-is (useful for quick
        plotting with NiftiLabelsMasker outputs).
    fsaverage : str
        FreeSurfer average mesh density.  ``"fsaverage5"`` (10 242 vertices,
        fast) or ``"fsaverage"`` (163 842 vertices, full resolution).
    surf : str
        Surface type: ``"inflated"`` (default), ``"pial"``, ``"flat"``.
    cmap : colormap, optional
        Override the default gradient-specific colourmap.
    vmin, vmax : float, optional
        Colour range.  Default: symmetric 95th-percentile of the map.
    threshold : float, optional
        Values between −threshold and +threshold are rendered transparent.
    title : str, optional
        Figure suptitle.
    colorbar, figsize, views, hemi : standard plotting params.
    bg_on_stat : bool
        Blend the sulcal depth background with the statistical map.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : list of matplotlib.axes.Axes
    """
    nl = _require("nilearn", "pip install nilearn")
    from nilearn import datasets, plotting, surface

    scores = np.asarray(gradient_result.gradients[:, component])
    cmap   = cmap or gradient_cmap(component)

    if vmin is None or vmax is None:
        _abs = np.abs(scores)
        _lim = np.percentile(_abs[_abs > 0], 95) if _abs.any() else 1.0
        vmin = -_lim if vmin is None else vmin
        vmax =  _lim if vmax is None else vmax

    fsavg      = datasets.fetch_surf_fsaverage(fsaverage)
    hemis      = [hemi] if hemi else ["left", "right"]
    n_views    = len(views)
    n_hemis    = len(hemis)
    n_cols     = n_views * n_hemis
    label      = title or f"G{component+1} gradient score"

    fig = plt.figure(figsize=figsize, facecolor="white")
    axes_list  = []
    col_idx    = 0

    for h in hemis:
        surf_mesh  = fsavg[f"infl_{h}"] if surf == "inflated" else fsavg[f"pial_{h}"]
        surf_bg    = fsavg[f"sulc_{h}"]

        # Expand parcel scores to vertices if parcellation available
        if parcellation is not None and hasattr(parcellation, f"labels_{h[0]}h"):
            labels     = getattr(parcellation, f"labels_{h[0]}h")
            n_verts    = len(labels)
            vertex_map = np.zeros(n_verts)
            for p_idx, score in enumerate(scores):
                vertex_map[labels == (p_idx + 1)] = score
            stat_map   = vertex_map
        else:
            stat_map = scores   # pass directly (nilearn handles this gracefully)

        for view in views:
            ax = fig.add_subplot(1, n_cols, col_idx + 1, projection="3d")
            plotting.plot_surf_stat_map(
                surf_mesh, stat_map,
                hemi        = h,
                view        = view,
                colorbar    = colorbar and (col_idx == n_cols - 1),
                cmap        = cmap,
                vmin        = vmin,
                vmax        = vmax,
                threshold   = threshold,
                bg_map      = surf_bg if bg_on_stat else None,
                alpha       = 0.9,
                axes        = ax,
                title       = f"{h.capitalize()} – {view}",
                colorbar_height = 0.5,
            )
            axes_list.append(ax)
            col_idx += 1

    if title:
        fig.suptitle(title, fontsize=11, fontweight="semibold", y=1.02)
    fig.tight_layout()
    return fig, axes_list


def plot_zmap_brain(
    normative_result,
    statistic: str = "mean_z",
    parcellation=None,
    fsaverage: str = "fsaverage5",
    cmap: Optional[Any] = None,
    symmetric_cbar: bool = True,
    z_threshold: float = 1.96,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 4.5),
) -> Tuple[plt.Figure, Any]:
    """Render a normative deviation Z-score map on the cortical surface.

    Parameters
    ----------
    normative_result : NormativeResult
        Output of :func:`~baybraingrads.normative.compute_z_scores`.
    statistic : str
        How to aggregate subjects: ``"mean_z"``, ``"prevalence"``,
        ``"mean_abs_z"``.  See :func:`~baybraingrads.normative.group_deviation_map`.
    z_threshold : float
        Values with |Z| below this threshold are rendered transparent.
    """
    from baybraingrads.normative import group_deviation_map
    group_map = group_deviation_map(normative_result, statistic)
    cmap = cmap or _ZMAP_CMAP

    # Determine symmetric limits
    vlim = np.nanpercentile(np.abs(group_map), 97)
    vmin, vmax = (-vlim, vlim) if symmetric_cbar else (None, None)

    # Create a synthetic GradientResult-like object for reuse
    class _FakeGrad:
        def __init__(self, g): self.gradients = g[:, None]; self.n_components = 1
    fake = _FakeGrad(group_map)

    stat_title = {
        "mean_z":      "Mean Z-score deviation",
        "prevalence":  "Fraction with extreme deviation",
        "mean_abs_z":  "Mean |Z| deviation",
    }.get(statistic, statistic)

    return plot_gradient_brain(
        fake, component=0,
        parcellation  = parcellation,
        fsaverage     = fsaverage,
        cmap          = cmap,
        vmin          = vmin,
        vmax          = vmax,
        threshold     = z_threshold if statistic == "mean_z" else None,
        title         = title or stat_title,
        figsize       = figsize,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ██  GRADIENT SPACE VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_gradient_scatter(
    gradient_results: Union[Any, List[Any]],
    parcellation=None,
    components: Tuple[int, int] = (0, 1),
    color_by: str = "network",
    group_labels: Optional[List[str]] = None,
    group_colors: Optional[Dict[str, str]] = None,
    alpha: float = 0.75,
    size: float = 14.0,
    density_contours: bool = True,
    highlight_parcels: Optional[List[int]] = None,
    annotate: bool = False,
    legend: bool = True,
    figsize: Tuple[float, float] = (5.5, 5.0),
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Scatter plot in gradient space, coloured by Yeo-7 network membership.

    This is the canonical gradient-space visualisation used in virtually
    every published gradient paper.  Each point represents one brain parcel.

    Parameters
    ----------
    gradient_results : GradientResult or list of GradientResult
        One result for a single subject / group, or a list to overlay multiple
        groups (each plotted with a different marker).
    parcellation : ParcellationInfo, optional
        Provides ``network_assignments`` and ``network_names`` for colouring.
    components : tuple of int
        Which gradient axes to plot on X and Y.  Default (0, 1) = G1 × G2.
    color_by : {'network', 'density', 'region_index'}
        Colour scheme for data points.
    group_labels : list of str, optional
        Labels for each result in ``gradient_results`` (used for legend).
    density_contours : bool
        Overlay kernel-density contours on the scatter.
    highlight_parcels : list of int, optional
        Parcel indices to annotate with name labels.
    figsize : tuple, title, ax : standard params.

    Returns
    -------
    fig, ax
    """
    if not isinstance(gradient_results, list):
        gradient_results = [gradient_results]

    fig, ax = (plt.subplots(figsize=figsize) if ax is None
               else (plt.gcf(), ax))

    xi, yi = components
    axis_labels = {0: "G1 (Principal)", 1: "G2", 2: "G3"}

    for g_idx, gres in enumerate(gradient_results):
        x = gres.gradients[:, xi]
        y = gres.gradients[:, yi]

        if color_by == "network" and parcellation is not None:
            net_ids   = np.asarray(parcellation.network_assignments)
            colors_pt = yeo_colors(net_ids, alpha=alpha)
        elif color_by == "density":
            xy  = np.vstack([x, y])
            kde = gaussian_kde(xy)
            z   = kde(xy)
            colors_pt = plt.cm.YlOrRd(z / z.max())
            colors_pt[:, 3] = alpha
        else:
            # Colour by region index (gradient of position)
            norm_idx  = np.linspace(0, 1, len(x))
            colors_pt = gradient_cmap(xi)(norm_idx)
            colors_pt[:, 3] = alpha

        marker = ["o", "s", "^", "D"][g_idx % 4]
        ax.scatter(x, y, c=colors_pt, s=size, marker=marker,
                   linewidths=0.2, edgecolors="white", rasterized=True,
                   label=group_labels[g_idx] if group_labels else None)

        # Kernel-density contours
        if density_contours and len(x) > 10:
            try:
                xy  = np.vstack([x, y])
                kde = gaussian_kde(xy, bw_method=0.35)
                xg  = np.linspace(x.min() - 0.1, x.max() + 0.1, 80)
                yg  = np.linspace(y.min() - 0.1, y.max() + 0.1, 80)
                XX, YY = np.meshgrid(xg, yg)
                ZZ  = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                lvls = np.percentile(ZZ[ZZ > 0], [20, 50, 80])
                ax.contour(XX, YY, ZZ, levels=lvls,
                           colors=["#cccccc", "#aaaaaa", "#888888"],
                           linewidths=[0.4, 0.6, 0.8], alpha=0.7)
            except Exception:
                pass

    # Network legend patches
    if legend and color_by == "network" and parcellation is not None:
        net_ids_unique = np.unique(np.asarray(parcellation.network_assignments))
        handles = [
            mpatches.Patch(
                facecolor=YEO7_COLORS.get(int(n), "#999999"),
                label=YEO7_NAMES.get(int(n), f"Net {n}"),
                linewidth=0.4, edgecolor="white",
            )
            for n in net_ids_unique
        ]
        ax.legend(handles=handles, ncol=2, framealpha=0.9,
                  handlelength=0.8, handleheight=0.8, fontsize=6.5,
                  loc="best")

    ax.set_xlabel(axis_labels.get(xi, f"G{xi+1}"), labelpad=4)
    ax.set_ylabel(axis_labels.get(yi, f"G{yi+1}"), labelpad=4)
    if title:
        ax.set_title(title, pad=6)
    _despine(ax)
    _add_origin_lines(ax)
    fig.tight_layout()
    return fig, ax


def plot_gradient_scatter_3d(
    gradient_result,
    parcellation=None,
    alpha: float = 0.70,
    size: float = 12.0,
    elev: int = 25,
    azim: int = -45,
    figsize: Tuple[float, float] = (6.0, 5.5),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """3-D scatter in G1 × G2 × G3 space, coloured by Yeo-7 network.

    Returns a rotatable 3-D axes showing how the three primary gradient
    axes partition the cortex.
    """
    fig = plt.figure(figsize=figsize)
    ax  = fig.add_subplot(111, projection="3d")

    G = gradient_result.gradients
    n = min(3, G.shape[1])
    x, y, z = (G[:, 0], G[:, 1] if n > 1 else np.zeros(G.shape[0]),
                G[:, 2] if n > 2 else np.zeros(G.shape[0]))

    if parcellation is not None:
        net_ids = np.asarray(parcellation.network_assignments)
        colors  = yeo_colors(net_ids, alpha=alpha)
    else:
        norm_x = (x - x.min()) / (x.ptp() + 1e-12)
        colors = _G1_CMAP(norm_x)
        colors[:, 3] = alpha

    ax.scatter(x, y, z, c=colors, s=size,
               depthshade=True, linewidths=0.0, rasterized=True)

    ax.set_xlabel("G1", labelpad=6)
    ax.set_ylabel("G2", labelpad=6)
    ax.set_zlabel("G3", labelpad=6)
    ax.view_init(elev=elev, azim=azim)
    ax.grid(False)
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_edgecolor("#dddddd")
    if title:
        ax.set_title(title, pad=10)
    fig.tight_layout()
    return fig, ax


def plot_scree(
    lambdas: np.ndarray,
    n_selected: Optional[int] = None,
    variance_threshold: float = 0.80,
    figsize: Tuple[float, float] = (4.5, 3.2),
    ax: Optional[plt.Axes] = None,
    title: str = "Gradient scree plot",
) -> Tuple[plt.Figure, plt.Axes]:
    """Publication-quality scree / variance-explained plot.

    Plots eigenvalues as a bar chart with a cumulative-variance curve
    overlaid, and marks the elbow / selected component count.

    Parameters
    ----------
    lambdas : array, shape (K,)
        Eigenvalues from :func:`~baybraingrads.gradients.select_n_components`.
    n_selected : int, optional
        Annotate the selected component with a dashed vertical line.
    variance_threshold : float
        Draw a horizontal line at this cumulative variance level (default 80 %).
    """
    fig, ax = (plt.subplots(figsize=figsize) if ax is None else (plt.gcf(), ax))

    k     = len(lambdas)
    lam   = np.asarray(lambdas)
    var   = lam / (lam.sum() + 1e-12) * 100
    cumvar = np.cumsum(var)
    comps = np.arange(1, k + 1)

    bars = ax.bar(comps, var, color=YEO7_COLORS[7], alpha=0.82,
                  edgecolor="white", linewidth=0.6, zorder=2)

    ax2 = ax.twinx()
    ax2.plot(comps, cumvar, color="#333333", lw=1.4, marker="o",
             ms=3.5, markerfacecolor="white", markeredgewidth=1.0, zorder=3)
    ax2.axhline(variance_threshold * 100, color="#777777",
                ls="--", lw=0.8, zorder=1)
    ax2.set_ylabel("Cumulative variance (%)", color="#333333")
    ax2.set_ylim(0, 105)
    ax2.tick_params(colors="#333333")
    ax2.spines["right"].set_color("#333333")
    ax2.spines["right"].set_linewidth(0.8)
    ax2.spines["top"].set_visible(False)

    if n_selected is not None:
        ax.axvline(n_selected + 0.5, color="#d64c2b",
                   ls="--", lw=1.1, zorder=4)
        ax.text(n_selected + 0.6, var.max() * 0.9,
                f" K={n_selected}", color="#d64c2b", fontsize=7, va="top")

    ax.set_xlabel("Gradient component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_xticks(comps)
    ax.set_xticklabels([f"G{i}" for i in comps], fontsize=7)
    ax.set_xlim(0.4, k + 0.6)
    ax.set_title(title, pad=6)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  NETWORK-LEVEL VISUALISATION  (including polar-brain)
# ─────────────────────────────────────────────────────────────────────────────

def plot_network_polar_brain(
    gradient_result,
    parcellation,
    component: int = 0,
    compare_result=None,
    compare_label: str = "Clinical",
    reference_label: str = "Reference",
    figsize: Tuple[float, float] = (6.0, 6.0),
    title: Optional[str] = None,
    fill_alpha: float = 0.35,
) -> Tuple[plt.Figure, plt.Axes]:
    """Radar / polar chart of per-network gradient scores with a brain inset.

    This distinctive figure type shows the mean gradient score of each Yeo-7
    network as a radial distance from the centre, with the seven networks
    arranged as angular spokes.  A stylised top-view brain silhouette is
    drawn at the centre, providing immediate anatomical context.  When two
    results are supplied, the group difference is shaded, making this ideal
    for ICU vs. Control comparisons.

    Parameters
    ----------
    gradient_result : GradientResult
        Primary / reference gradient result.
    parcellation : ParcellationInfo
        Provides ``network_assignments``.
    component : int
        Gradient component to display (default 0 = G1).
    compare_result : GradientResult, optional
        Second gradient result to overlay (e.g., clinical group).
    compare_label, reference_label : str
        Legend labels.
    figsize, title, fill_alpha : standard params.

    Returns
    -------
    fig, ax  (polar axes)
    """
    net_ids   = np.asarray(parcellation.network_assignments)
    net_names = [YEO7_NAMES.get(n, f"Net{n}")
                 for n in sorted(np.unique(net_ids))]
    unique_nets = sorted(np.unique(net_ids).tolist())
    n_nets      = len(unique_nets)

    def _net_means(gres):
        scores = gres.gradients[:, component]
        return np.array([
            scores[net_ids == n].mean() for n in unique_nets
        ])

    ref_means  = _net_means(gradient_result)
    comp_means = _net_means(compare_result) if compare_result else None

    # Normalise to [0, 1] for radar
    all_vals  = ref_means if comp_means is None else np.concatenate([ref_means, comp_means])
    v_min, v_max = all_vals.min(), all_vals.max()
    v_range   = v_max - v_min + 1e-12
    norm_ref  = (ref_means  - v_min) / v_range
    norm_comp = ((comp_means - v_min) / v_range) if comp_means is not None else None

    # ── Build polar figure ──────────────────────────────────────────────────
    fig = plt.figure(figsize=figsize, facecolor="white")
    ax  = fig.add_subplot(111, polar=True)

    angles = np.linspace(0, 2 * np.pi, n_nets, endpoint=False)
    # Close the polygon
    angles_c  = np.append(angles, angles[0])
    norm_ref_c = np.append(norm_ref, norm_ref[0])

    # Reference polygon
    ax.plot(angles_c, norm_ref_c, color=CLINICAL_PALETTE["Control"],
            lw=2.0, zorder=3, label=reference_label)
    ax.fill(angles_c, norm_ref_c,
            color=CLINICAL_PALETTE["Control"], alpha=fill_alpha, zorder=2)

    # Comparison polygon
    if comp_means is not None:
        norm_comp_c = np.append(norm_comp, norm_comp[0])
        ax.plot(angles_c, norm_comp_c, color=CLINICAL_PALETTE["ICU"],
                lw=2.0, zorder=3, label=compare_label)
        ax.fill(angles_c, norm_comp_c,
                color=CLINICAL_PALETTE["ICU"], alpha=fill_alpha, zorder=2)

    # Spoke dots
    for i, (a, r, n) in enumerate(zip(angles, norm_ref, unique_nets)):
        col = YEO7_COLORS.get(n, "#999999")
        ax.scatter([a], [r], color=col, s=50, zorder=5,
                   edgecolors="white", linewidths=0.8)

    # Concentric grid rings
    for r_ring in [0.25, 0.50, 0.75, 1.00]:
        ring_a = np.linspace(0, 2 * np.pi, 200)
        ax.plot(ring_a, [r_ring] * 200,
                color="#dddddd", lw=0.5, zorder=0)

    # Axis spoke labels with Yeo network colours
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.set_yticks([])
    ax.set_ylim(0, 1.25)
    ax.spines["polar"].set_visible(False)

    for i, (a, n) in enumerate(zip(angles, unique_nets)):
        col  = YEO7_COLORS.get(n, "#999999")
        name = net_names[i]
        r_txt = 1.10
        ha    = "center"
        x_txt = r_txt * np.cos(a - np.pi / 2)
        y_txt = r_txt * np.sin(a - np.pi / 2)
        # Transform from data coords to axes coords for the spoke label
        ax.annotate(
            name,
            xy=(a, r_txt),
            fontsize=7.5,
            color=col,
            fontweight="semibold",
            ha="center", va="center",
        )

    # ── Brain silhouette inset at the centre ───────────────────────────────
    # Build an Axes inset in data coordinates centred at (0.5, 0.5) in figure
    ax_brain = fig.add_axes(
        [0.375, 0.375, 0.25, 0.25],  # [left, bottom, width, height] in figure
        zorder=10,
    )
    _draw_brain_silhouette(
        ax_brain,
        outline    = "top",
        scale      = 0.80,
        center     = (0.0, 0.0),
        facecolor  = "#f4ede0",
        edgecolor  = "#7a7a7a",
        lw         = 1.2,
        alpha      = 0.95,
    )
    # Interhemispheric fissure line
    ax_brain.plot([0, 0], [-0.30, 0.96], color="#aaaaaa",
                  lw=0.6, zorder=3, solid_capstyle="round")
    ax_brain.set_xlim(-1.05, 1.05)
    ax_brain.set_ylim(-0.50, 1.05)
    ax_brain.set_aspect("equal")
    ax_brain.axis("off")
    ax_brain.set_facecolor("none")

    # ── Legend & title ──────────────────────────────────────────────────────
    handles = [
        plt.Line2D([0], [0], color=CLINICAL_PALETTE["Control"], lw=2.0,
                   label=reference_label),
    ]
    if comp_means is not None:
        handles.append(
            plt.Line2D([0], [0], color=CLINICAL_PALETTE["ICU"], lw=2.0,
                       label=compare_label)
        )
    ax.legend(handles=handles, loc="lower right",
              bbox_to_anchor=(1.25, -0.05), framealpha=0.9, fontsize=7)

    comp_name = f"G{component + 1}"
    suptitle  = title or f"Yeo-7 network profiles — {comp_name}"
    fig.suptitle(suptitle, y=0.98, fontsize=10, fontweight="semibold")
    return fig, ax


def plot_network_bar(
    gradient_result,
    parcellation,
    components: List[int] = (0, 1, 2),
    compare_result=None,
    compare_label: str = "Clinical",
    reference_label: str = "Reference",
    figsize: Tuple[float, float] = (8.0, 3.0),
    title: Optional[str] = None,
    error_type: str = "sem",
) -> Tuple[plt.Figure, np.ndarray]:
    """Grouped bar chart of per-network mean gradient scores.

    Parameters
    ----------
    error_type : {'sem', 'std', 'ci95'}
        Error bar type.
    """
    net_ids   = np.asarray(parcellation.network_assignments)
    unique    = sorted(np.unique(net_ids).tolist())
    n_nets    = len(unique)
    n_comps   = len(components)
    n_groups  = 2 if compare_result else 1

    fig, axes = plt.subplots(1, n_comps, figsize=figsize, sharey=False)
    if n_comps == 1:
        axes = [axes]

    for ci_idx, comp in enumerate(components):
        ax    = axes[ci_idx]
        G_ref = gradient_result.gradients[:, comp]
        G_cmp = compare_result.gradients[:, comp] if compare_result else None

        bar_x = np.arange(n_nets)
        w     = 0.38

        for net_idx, net in enumerate(unique):
            mask   = net_ids == net
            col    = YEO7_COLORS.get(net, "#999999")
            ref_v  = G_ref[mask].mean()
            ref_e  = _error_bar(G_ref[mask], error_type)
            x_pos  = net_idx - w / 2 if G_cmp is not None else net_idx

            ax.bar(x_pos, ref_v, w, color=col, alpha=0.85,
                   edgecolor="white", lw=0.5,
                   yerr=ref_e, error_kw={"lw": 0.8, "capsize": 2.0},
                   label=reference_label if net_idx == 0 else None)

            if G_cmp is not None:
                cmp_v = G_cmp[mask].mean()
                cmp_e = _error_bar(G_cmp[mask], error_type)
                ax.bar(net_idx + w / 2, cmp_v, w,
                       color=col, alpha=0.45,
                       edgecolor=col, lw=0.8, hatch="//",
                       yerr=cmp_e, error_kw={"lw": 0.8, "capsize": 2.0},
                       label=compare_label if net_idx == 0 else None)

        ax.axhline(0, color="#555555", lw=0.6)
        ax.set_xticks(bar_x)
        ax.set_xticklabels(
            [YEO7_NAMES.get(n, f"Net{n}") for n in unique],
            rotation=40, ha="right", fontsize=6.5
        )
        ax.set_xlabel("")
        ax.set_ylabel(f"G{comp+1} score", fontsize=7.5)
        ax.set_title(f"G{comp+1}", fontsize=9, pad=4)
        _despine(ax)
        if ci_idx == 0 and compare_result:
            ax.legend(fontsize=6.5, loc="best")

    if title:
        fig.suptitle(title, fontsize=10, fontweight="semibold")
    fig.tight_layout()
    return fig, np.array(axes)


def plot_network_heatmap(
    gradient_results: List[Any],
    parcellation,
    components: List[int] = (0, 1, 2),
    group_labels: Optional[List[str]] = None,
    figsize: Tuple[float, float] = (6.0, 3.5),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Network × gradient component heatmap showing group-mean scores.

    Each cell shows the mean gradient score for a given Yeo-7 network (rows)
    and gradient component (columns), averaged over all provided results.
    This is a compact, information-dense summary of the gradient organisation.
    """
    if not isinstance(gradient_results, list):
        gradient_results = [gradient_results]
    net_ids   = np.asarray(parcellation.network_assignments)
    unique    = sorted(np.unique(net_ids).tolist())
    n_nets    = len(unique)
    n_comps   = len(components)

    mat = np.zeros((n_nets, n_comps))
    for ci_idx, comp in enumerate(components):
        mean_g = np.mean(
            [gr.gradients[:, comp] for gr in gradient_results], axis=0
        )
        for ni, net in enumerate(unique):
            mat[ni, ci_idx] = mean_g[net_ids == net].mean()

    fig, ax = plt.subplots(figsize=figsize)
    vlim = np.abs(mat).max()
    im   = ax.imshow(mat, aspect="auto",
                     cmap=_G1_CMAP, vmin=-vlim, vmax=vlim)

    ax.set_xticks(range(n_comps))
    ax.set_xticklabels([f"G{c+1}" for c in components], fontsize=8)
    ax.set_yticks(range(n_nets))
    ax.set_yticklabels([YEO7_NAMES.get(n, f"Net{n}") for n in unique], fontsize=7.5)

    # Network colour squares on y-axis
    for ni, net in enumerate(unique):
        col = YEO7_COLORS.get(net, "#999999")
        ax.add_patch(
            plt.Rectangle((-0.72, ni - 0.47), 0.32, 0.94,
                           color=col, transform=ax.transData, clip_on=False)
        )

    # Cell value annotations
    for i in range(n_nets):
        for j in range(n_comps):
            ax.text(j, i, f"{mat[i, j]:.2f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if abs(mat[i, j]) > vlim * 0.5 else "#333333")

    _add_colorbar(ax, im, label="Mean gradient score")
    ax.set_title(title or "Network × gradient component", pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  CONNECTIVITY & SC-FC COUPLING
# ─────────────────────────────────────────────────────────────────────────────

def plot_connectivity_matrix(
    matrix: np.ndarray,
    parcellation=None,
    cmap: Optional[Any] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    title: str = "Connectivity matrix",
    figsize: Tuple[float, float] = (6.5, 5.5),
    sort_by_network: bool = True,
    show_network_bars: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """Publication-quality connectivity matrix heatmap.

    Optionally re-orders parcels by Yeo-7 network membership and overlays
    colour-coded network bars on the axes for immediate anatomical context.

    Parameters
    ----------
    matrix : np.ndarray, shape (N, N)
        Symmetric connectivity matrix (FC or SC).
    sort_by_network : bool
        If ``True``, re-order parcels so that each network is contiguous.
    show_network_bars : bool
        Draw thin colour bars along the top and left axes indicating network
        membership of each parcel.
    """
    W     = np.asarray(matrix, dtype=float)
    N     = W.shape[0]
    order = np.arange(N)

    if parcellation is not None and sort_by_network and hasattr(
        parcellation, "network_assignments"
    ):
        order = np.argsort(parcellation.network_assignments)
        W     = W[np.ix_(order, order)]

    cmap  = cmap or "RdBu_r"
    vlim  = np.percentile(np.abs(W[W != 0]), 98) if vmin is None else abs(vmin)
    vmin  = -vlim if vmin is None else vmin
    vmax  =  vlim if vmax is None else vmax

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(W, cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect="auto", interpolation="nearest")

    # Network boundary lines and colour bars
    if parcellation is not None and sort_by_network and hasattr(
        parcellation, "network_assignments"
    ):
        nets_sorted = parcellation.network_assignments[order]
        unique_n    = np.unique(nets_sorted)
        boundaries  = []
        for n in unique_n:
            idx = np.where(nets_sorted == n)[0]
            boundaries.append(idx[0] - 0.5)
            if show_network_bars:
                col = YEO7_COLORS.get(int(n), "#999999")
                # Top bar
                ax.add_patch(plt.Rectangle(
                    (idx[0] - 0.5, -8), len(idx), 5,
                    color=col, transform=ax.transData, clip_on=False
                ))
                # Left bar
                ax.add_patch(plt.Rectangle(
                    (-8, idx[0] - 0.5), 5, len(idx),
                    color=col, transform=ax.transData, clip_on=False
                ))
        boundaries.append(N - 0.5)
        for b in boundaries:
            ax.axhline(b, color="white", lw=0.4, alpha=0.7)
            ax.axvline(b, color="white", lw=0.4, alpha=0.7)

    _add_colorbar(ax, im, label="Connectivity (r)")
    ax.set_xlabel("Parcel index (sorted by network)")
    ax.set_ylabel("Parcel index (sorted by network)")
    ax.set_title(title, pad=7)
    ax.tick_params(length=0)
    fig.tight_layout()
    return fig, ax


def plot_scfc_coupling(
    scfc_result,
    gradient_result,
    component: int = 0,
    parcellation=None,
    figsize: Tuple[float, float] = (8.0, 3.5),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """SC-FC coupling vs. gradient position scatter + LOWESS trend.

    A two-panel figure: left panel shows coupling coefficient per parcel as
    a function of gradient score (the key result of Vázquez-Rodríguez et al.,
    2019); right panel shows mean coupling per Yeo network as a bar chart.

    Parameters
    ----------
    scfc_result : SCFCCouplingResult
        Output of :func:`~baybraingrads.scfc.compute_scfc_coupling`.
    gradient_result : GradientResult
    component : int
        Gradient component to plot on the x-axis.
    """
    coupling = np.asarray(scfc_result.coupling_coefficients)
    g_scores = gradient_result.gradients[:, component]
    valid    = np.isfinite(coupling) & np.isfinite(g_scores)
    x, y     = g_scores[valid], coupling[valid]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # ── Panel A: scatter + LOWESS ───────────────────────────────────────────
    ax = axes[0]
    if parcellation is not None:
        net_ids = np.asarray(parcellation.network_assignments)[valid]
        colors  = yeo_colors(net_ids, alpha=0.75)
    else:
        colors = gradient_cmap(component)(
            (x - x.min()) / (x.ptp() + 1e-12)
        )

    ax.scatter(x, y, c=colors, s=15, linewidths=0.0, rasterized=True)

    # LOWESS
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess as _lowess
        smoothed = _lowess(y, x, frac=0.4, it=2, return_sorted=True)
        ax.plot(smoothed[:, 0], smoothed[:, 1], color="#222222",
                lw=1.8, zorder=4, label="LOWESS")
    except ImportError:
        z  = np.polyfit(x, y, 2)
        xp = np.linspace(x.min(), x.max(), 200)
        ax.plot(xp, np.polyval(z, xp), color="#222222", lw=1.8)

    r, p = spearmanr(x, y)
    ax.text(0.05, 0.95, f"$\\rho$ = {r:.3f}\np = {p:.3g}",
            transform=ax.transAxes, fontsize=7,
            va="top", bbox=dict(boxstyle="round,pad=0.3",
                               fc="white", ec="#cccccc", lw=0.6))
    ax.set_xlabel(f"G{component+1} score", labelpad=4)
    ax.set_ylabel("SC-FC coupling ($\\rho$)", labelpad=4)
    ax.set_title("SC-FC coupling vs. gradient", pad=5)
    _despine(ax)

    # ── Panel B: per-network mean coupling ─────────────────────────────────
    ax2 = axes[1]
    if parcellation is not None:
        net_ids_all = np.asarray(parcellation.network_assignments)
        unique_nets = sorted(np.unique(net_ids_all).tolist())
        net_means   = np.array([coupling[net_ids_all == n].mean()
                                 for n in unique_nets])
        net_sems    = np.array([_error_bar(coupling[net_ids_all == n], "sem")
                                 for n in unique_nets])
        net_cols    = [YEO7_COLORS.get(n, "#999999") for n in unique_nets]
        xb          = np.arange(len(unique_nets))

        ax2.bar(xb, net_means, color=net_cols, alpha=0.87,
                edgecolor="white", lw=0.5,
                yerr=net_sems, error_kw={"lw": 0.8, "capsize": 2.5})
        ax2.axhline(0, color="#555555", lw=0.6)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(
            [YEO7_NAMES.get(n, f"N{n}") for n in unique_nets],
            rotation=40, ha="right", fontsize=6.5
        )
        ax2.set_ylabel("Mean coupling ($\\rho$)", labelpad=4)
        ax2.set_title("Per-network coupling", pad=5)
        _despine(ax2)

    if title:
        fig.suptitle(title, fontsize=10, fontweight="semibold", y=1.02)
    fig.tight_layout()
    return fig, axes


# ─────────────────────────────────────────────────────────────────────────────
# ██  NORMATIVE DEVIATION PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_normative_deviation_heatmap(
    normative_result,
    parcellation=None,
    sort_by_network: bool = True,
    zscore_clip: float = 4.0,
    figsize: Tuple[float, float] = (9.0, 4.5),
    title: str = "Normative Z-score deviation map",
) -> Tuple[plt.Figure, plt.Axes]:
    """Subject × parcel Z-score heatmap with network annotation.

    Each row is a clinical subject; each column is a brain parcel (optionally
    re-ordered by Yeo network).  Extreme deviations are immediately visible
    as saturated red or blue cells.  This is the key figure for characterising
    *inter-individual heterogeneity* — the signature finding of normative
    modelling studies.
    """
    Z = normative_result.z_scores.copy()
    n_s, n_p = Z.shape
    order    = np.arange(n_p)

    if parcellation is not None and sort_by_network and hasattr(
        parcellation, "network_assignments"
    ):
        order = np.argsort(parcellation.network_assignments)
        Z     = Z[:, order]

    Z = np.clip(Z, -zscore_clip, zscore_clip)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(Z, aspect="auto", cmap=_ZMAP_CMAP,
                   vmin=-zscore_clip, vmax=zscore_clip,
                   interpolation="nearest")

    # Network boundary lines
    if parcellation is not None and sort_by_network and hasattr(
        parcellation, "network_assignments"
    ):
        nets_s = parcellation.network_assignments[order]
        for n in np.unique(nets_s):
            idx = np.where(nets_s == n)[0]
            ax.axvline(idx[-1] + 0.5, color="white", lw=0.5, alpha=0.7)
            # Network label at top
            ax.text(
                idx.mean(), -0.8,
                YEO7_NAMES.get(int(n), ""),
                ha="center", va="top", fontsize=5.5,
                color=YEO7_COLORS.get(int(n), "#999"),
                transform=ax.transData, clip_on=False,
            )

    # Subject labels on y-axis
    sids = normative_result.subject_ids
    if sids:
        ax.set_yticks(range(n_s))
        ax.set_yticklabels(sids, fontsize=5.5)
    else:
        ax.set_yticks(range(n_s))
        ax.set_yticklabels([f"S{i+1}" for i in range(n_s)], fontsize=5.5)

    ax.set_xlabel("Parcel (sorted by network)", labelpad=4)
    ax.set_ylabel("Subject", labelpad=4)
    ax.set_title(title, pad=8)

    cbar = _add_colorbar(ax, im, label="Z-score", shrink=0.6)
    cbar.set_ticks([-zscore_clip, -2, 0, 2, zscore_clip])
    cbar.set_ticklabels([f"≤−{zscore_clip:.0f}", "−2", "0", "+2",
                         f"≥+{zscore_clip:.0f}"])
    fig.tight_layout()
    return fig, ax


def plot_normative_violin(
    normative_result,
    parcellation=None,
    statistic: str = "mean_abs_z",
    figsize: Tuple[float, float] = (7.0, 3.5),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Per-network violin plot of normative Z-scores across subjects.

    Shows how the deviation severity is distributed across subjects for each
    Yeo network, using violins with embedded strip plots.
    """
    import matplotlib.collections as mc

    Z        = normative_result.z_scores     # (n_subjects, n_parcels)
    net_ids  = np.asarray(parcellation.network_assignments)
    unique   = sorted(np.unique(net_ids).tolist())

    fig, ax = plt.subplots(figsize=figsize)

    for xi, net in enumerate(unique):
        mask = net_ids == net
        if statistic == "mean_abs_z":
            vals = np.abs(Z[:, mask]).mean(axis=1)
        elif statistic == "mean_z":
            vals = Z[:, mask].mean(axis=1)
        elif statistic == "n_extreme":
            vals = (np.abs(Z[:, mask]) >= normative_result.z_threshold).sum(axis=1).astype(float)
        else:
            vals = Z[:, mask].mean(axis=1)

        col = YEO7_COLORS.get(net, "#999999")

        # Violin body
        if len(vals) >= 5:
            try:
                kde    = gaussian_kde(vals, bw_method=0.5)
                yy     = np.linspace(vals.min() - 0.2, vals.max() + 0.2, 200)
                density = kde(yy)
                density /= density.max() * 2.5   # normalise width
                ax.fill_betweenx(yy, xi - density, xi + density,
                                 alpha=0.45, color=col)
                ax.plot(xi - density, yy, lw=0.5, color=col, alpha=0.7)
                ax.plot(xi + density, yy, lw=0.5, color=col, alpha=0.7)
            except Exception:
                pass

        # Strip jitter
        jitter = np.random.default_rng(42 + xi).uniform(-0.12, 0.12, len(vals))
        ax.scatter(xi + jitter, vals, color=col, s=18, alpha=0.8,
                   edgecolors="white", linewidths=0.4, zorder=3)

        # Median line
        ax.plot([xi - 0.18, xi + 0.18], [np.median(vals)] * 2,
                color="#333333", lw=1.8, solid_capstyle="round", zorder=4)

    ax.set_xticks(range(len(unique)))
    ax.set_xticklabels(
        [YEO7_NAMES.get(n, f"Net{n}") for n in unique],
        rotation=35, ha="right", fontsize=7
    )
    stat_labels = {
        "mean_abs_z": "Mean |Z|",
        "mean_z":     "Mean Z-score",
        "n_extreme":  "N extreme parcels",
    }
    ax.set_ylabel(stat_labels.get(statistic, statistic), labelpad=4)
    ax.set_title(title or "Normative deviation by network", pad=6)
    ax.axhline(normative_result.z_threshold, color="#cc3333",
               ls="--", lw=0.9, alpha=0.7, label=f"|Z| = {normative_result.z_threshold}")
    ax.legend(fontsize=6.5)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_individual_deviation_profile(
    normative_result,
    subject_index: int,
    parcellation=None,
    figsize: Tuple[float, float] = (8.0, 3.0),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Fingerprint plot of a single subject's normative Z-scores.

    The z-map is displayed as a horizontal barcode, sorted by Yeo-7 network.
    Extremely deviating parcels are highlighted.  This patient-level figure
    is appropriate for clinical case descriptions.
    """
    Z        = normative_result.z_scores[subject_index]
    net_ids  = np.asarray(parcellation.network_assignments) if parcellation else None
    z_thr    = normative_result.z_threshold
    sid      = (normative_result.subject_ids[subject_index]
                if normative_result.subject_ids else f"Subject {subject_index+1}")

    if net_ids is not None:
        order = np.argsort(net_ids)
        Z_s   = Z[order]
        nets  = net_ids[order]
    else:
        Z_s   = Z
        nets  = np.ones(len(Z), dtype=int)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(Z_s))

    # Coloured by direction
    pos_mask = Z_s >=  z_thr
    neg_mask = Z_s <= -z_thr

    ax.bar(x[~pos_mask & ~neg_mask], Z_s[~pos_mask & ~neg_mask],
           color="#aec6e8", edgecolor="none", width=1.0, label="Within norm")
    ax.bar(x[pos_mask], Z_s[pos_mask],
           color="#d64c2b", edgecolor="none", width=1.0, label="Above (+)")
    ax.bar(x[neg_mask], Z_s[neg_mask],
           color="#3a6fa0", edgecolor="none", width=1.0, label="Below (−)")

    ax.axhline( z_thr, color="#888888", lw=0.8, ls="--", alpha=0.6)
    ax.axhline(-z_thr, color="#888888", lw=0.8, ls="--", alpha=0.6)
    ax.axhline(0, color="#444444", lw=0.5)

    if net_ids is not None:
        for n in np.unique(nets):
            idx = np.where(nets == n)[0]
            ax.axvline(idx[-1] + 0.5, color="white", lw=0.8)
            ax.text(idx.mean(), ax.get_ylim()[0] * 1.01 if ax.get_ylim()[0] < 0
                    else ax.get_ylim()[0] - 0.15,
                    YEO7_NAMES.get(int(n), ""),
                    ha="center", fontsize=5, color=YEO7_COLORS.get(int(n), "#999"))

    ax.set_xlim(-0.5, len(Z_s) - 0.5)
    ax.set_xlabel("Parcel (sorted by network)", labelpad=4)
    ax.set_ylabel("Z-score deviation", labelpad=4)
    ax.set_title(title or f"Normative deviation profile — {sid}", pad=6)
    ax.legend(fontsize=6.5, ncol=3, loc="upper right")
    _despine(ax)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  BAYESIAN INFERENCE PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_bayesian_forest(
    bayes_result,
    var_name: str = "delta_net",
    hdi_prob: float = 0.89,
    group_labels: Optional[List[str]] = None,
    figsize: Tuple[float, float] = (5.5, 4.0),
    title: Optional[str] = None,
    rope: Optional[Tuple[float, float]] = None,
    zero_line: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """Forest plot of Bayesian posterior estimates for network-level effects.

    Displays the posterior mean and HDI for each network, sorted by posterior
    mean.  Optional ROPE (region of practical equivalence) shading highlights
    networks where the effect is too small to matter.

    Parameters
    ----------
    bayes_result : BayesianFitResult
        Fitted Bayesian model (group comparison or regression).
    var_name : str
        Posterior variable to plot (e.g., ``"delta_net"``, ``"beta_SOFA"``).
    hdi_prob : float
        HDI probability mass.  Default 0.89 (McElreath, 2020).
    rope : tuple (lo, hi), optional
        Region of practical equivalence bounds.  Values whose HDI falls
        entirely within the ROPE are annotated as practically equivalent to
        zero.
    zero_line : bool
        Draw a dashed vertical line at zero.
    """
    az = _require("arviz", "pip install arviz")
    idata = bayes_result.idata

    try:
        samples = idata.posterior[var_name].values   # (chains, draws, ...)
    except KeyError:
        raise ValueError(
            f"Variable '{var_name}' not found in posterior. "
            f"Available: {list(idata.posterior.data_vars)}"
        )

    # Flatten chains × draws
    samples_flat = samples.reshape(-1, *samples.shape[2:])
    n_params     = samples_flat.shape[1] if samples_flat.ndim > 1 else 1

    if samples_flat.ndim == 1:
        samples_flat = samples_flat[:, None]

    means = samples_flat.mean(axis=0)
    hdi   = az.hdi(samples_flat, hdi_prob=hdi_prob)

    # Sort by mean
    sort_idx = np.argsort(means)[::-1]

    fig, ax = plt.subplots(figsize=figsize)
    y_pos   = np.arange(n_params)

    if rope is not None:
        ax.axvspan(rope[0], rope[1], color="#eeeeee", zorder=0,
                   label=f"ROPE ({rope[0]:.2f}, {rope[1]:.2f})")

    if zero_line:
        ax.axvline(0, color="#555555", lw=0.9, ls="--", zorder=1)

    # Labels
    if group_labels:
        labels = [group_labels[i] for i in sort_idx[:n_params]]
    else:
        labels = [YEO7_NAMES_LONG.get(i + 1, f"Net {i+1}")
                  for i in sort_idx[:n_params]]

    hdi_vals = np.array(hdi).reshape(n_params, 2) if n_params > 1 else np.array(hdi).reshape(1, 2)

    for rank, orig_i in enumerate(sort_idx):
        m  = means[orig_i]
        lo = hdi_vals[orig_i, 0]
        hi = hdi_vals[orig_i, 1]
        y  = y_pos[rank]

        # Determine colour: HDI excludes 0 → significant
        excludes_zero = (lo > 0) or (hi < 0)
        col           = "#d64c2b" if excludes_zero else "#3a6fa0"
        fill_col      = col + "28"   # 16% opacity fill

        ax.barh(y, hi - lo, left=lo, height=0.55,
                color=fill_col, edgecolor="none", zorder=2)
        ax.plot([lo, hi], [y, y], color=col, lw=2.0, zorder=3,
                solid_capstyle="round")
        ax.scatter([m], [y], color=col, s=50, zorder=4,
                   edgecolors="white", linewidths=1.0)

        # Label to the right
        ax.text(hi + (hi - lo) * 0.08, y,
                f"{m:+.3f} [{lo:+.2f}, {hi:+.2f}]",
                va="center", fontsize=6.5, color="#333333")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel(f"{var_name} posterior ({int(hdi_prob*100)}% HDI)", labelpad=4)
    ax.set_title(title or f"Posterior forest plot — {var_name}", pad=6)
    if rope is not None:
        ax.legend(fontsize=6.5)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_bayesian_regression(
    bayes_result,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    predictor_name: str = "x",
    hdi_prob: float = 0.89,
    n_draws: int = 200,
    figsize: Tuple[float, float] = (4.8, 4.0),
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    color: str = CLINICAL_PALETTE["ICU"],
) -> Tuple[plt.Figure, plt.Axes]:
    """Bayesian regression plot with posterior mean and HDI shading.

    Draws the posterior regression line and its uncertainty band by plotting
    *n_draws* samples from the posterior predictive distribution as
    semi-transparent lines.  The observed data points are overlaid.

    Parameters
    ----------
    x_obs, y_obs : array-like, shape (n,)
        Observed predictor and outcome values (in standardised units if
        the model was fitted with ``standardise=True``).
    """
    idata = bayes_result.idata

    fig, ax = (plt.subplots(figsize=figsize) if ax is None else (plt.gcf(), ax))

    x = np.asarray(x_obs, dtype=float)
    y = np.asarray(y_obs, dtype=float)

    # Extract posterior samples of intercept and slope
    try:
        alpha_s = idata.posterior["alpha"].values.flatten()
        beta_s  = idata.posterior[f"beta_{predictor_name}"].values.flatten()
    except KeyError:
        # Fallback: try "beta_pred"
        try:
            beta_s = idata.posterior["beta_pred"].values.flatten()
            alpha_s = idata.posterior["alpha"].values.flatten()
        except KeyError:
            raise ValueError(
                f"Could not find alpha or beta_{predictor_name} in posterior."
            )

    # Plot posterior sample lines
    rng  = np.random.default_rng(42)
    idxs = rng.choice(len(alpha_s), size=min(n_draws, len(alpha_s)), replace=False)
    x_line = np.linspace(x.min() - 0.3 * x.ptp(), x.max() + 0.3 * x.ptp(), 100)
    for i in idxs:
        ax.plot(x_line, alpha_s[i] + beta_s[i] * x_line,
                color=color, alpha=0.06, lw=0.7, zorder=1)

    # Posterior mean line
    mu_line = alpha_s.mean() + beta_s.mean() * x_line
    ax.plot(x_line, mu_line, color=color, lw=2.0, zorder=3,
            label=f"Posterior mean ($\\beta$={beta_s.mean():.3f})")

    # HDI band (via direct percentile)
    alpha_lo = (1 - hdi_prob) / 2
    y_lo = np.percentile(
        alpha_s[:, None] + beta_s[:, None] * x_line[None, :],
        alpha_lo * 100, axis=0
    )
    y_hi = np.percentile(
        alpha_s[:, None] + beta_s[:, None] * x_line[None, :],
        (1 - alpha_lo) * 100, axis=0
    )
    ax.fill_between(x_line, y_lo, y_hi, color=color, alpha=0.20,
                    label=f"{int(hdi_prob*100)}% HDI", zorder=2)

    # Data points
    ax.scatter(x, y, color="#333333", s=22, zorder=4,
               edgecolors="white", linewidths=0.6, alpha=0.9)

    # Annotate β HDI in text box
    az = _try_import("arviz")
    if az is not None:
        try:
            hdi_b = az.hdi(beta_s, hdi_prob=hdi_prob)
            ax.text(0.05, 0.95,
                    f"$\\beta$ = {beta_s.mean():.3f}\n"
                    f"89% HDI [{hdi_b[0]:.3f}, {hdi_b[1]:.3f}]",
                    transform=ax.transAxes, fontsize=7, va="top",
                    bbox=dict(boxstyle="round,pad=0.3",
                              fc="white", ec="#cccccc", lw=0.6))
        except Exception:
            pass

    ax.set_xlabel(predictor_name, labelpad=4)
    ax.set_ylabel("Gradient score (standardised)", labelpad=4)
    ax.set_title(title or f"Bayesian regression — {predictor_name}", pad=6)
    ax.legend(fontsize=7, loc="lower right")
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_bayesian_posterior_dist(
    bayes_result,
    var_names: Optional[List[str]] = None,
    hdi_prob: float = 0.89,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """Grid of posterior density plots for selected variables.

    Draws a kernel-density estimate of each parameter's posterior marginal
    distribution, with 89 % HDI shaded and the posterior mean marked.  This
    is more customisable than ArviZ's default ``plot_posterior`` and uses the
    BayBrainGrads style.

    Parameters
    ----------
    var_names : list of str, optional
        Variables to display.  Defaults to key summary statistics from the
        model.
    """
    az    = _require("arviz", "pip install arviz")
    idata = bayes_result.idata

    if var_names is None:
        var_names = [v for v in idata.posterior.data_vars
                     if "delta" in v or "beta" in v or "sigma" in v][:8]

    n     = len(var_names)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fw, fh = figsize or (ncols * 2.8, nrows * 2.4)

    fig, axes = plt.subplots(nrows, ncols, figsize=(fw, fh))
    axes_flat = np.array(axes).flatten()

    alpha_lo = (1 - hdi_prob) / 2

    for i, vname in enumerate(var_names):
        ax = axes_flat[i]
        try:
            samp = idata.posterior[vname].values.flatten()
        except KeyError:
            ax.set_visible(False)
            continue

        xs = np.linspace(samp.min() - 0.5 * samp.std(),
                         samp.max() + 0.5 * samp.std(), 400)
        try:
            kde  = gaussian_kde(samp, bw_method="scott")
            dens = kde(xs)
        except Exception:
            ax.hist(samp, bins=30, density=True,
                    color=YEO7_COLORS[7], alpha=0.7)
            ax.set_title(vname, fontsize=7.5)
            _despine(ax)
            continue

        hdi_lo = np.percentile(samp, alpha_lo * 100)
        hdi_hi = np.percentile(samp, (1 - alpha_lo) * 100)
        mean_v = samp.mean()

        ax.plot(xs, dens, color=YEO7_COLORS[7], lw=1.6)
        hdi_mask = (xs >= hdi_lo) & (xs <= hdi_hi)
        ax.fill_between(xs[hdi_mask], dens[hdi_mask],
                        color=YEO7_COLORS[7], alpha=0.35)
        ax.axvline(mean_v, color=YEO7_COLORS[7], lw=1.2, ls="-")
        ax.axvline(0, color="#aaaaaa", lw=0.7, ls="--")
        ax.set_xlabel(vname, fontsize=6.5, labelpad=2)
        ax.set_yticks([])
        ax.set_title(f"μ={mean_v:.3f}", fontsize=7, pad=3)
        _despine(ax)
        ax.spines["left"].set_visible(False)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=10, fontweight="semibold", y=1.01)
    fig.tight_layout()
    return fig, axes_flat


def plot_bayesian_diagnostics(
    bayes_result,
    figsize: Tuple[float, float] = (9.0, 3.5),
    title: str = "MCMC convergence diagnostics",
) -> Tuple[plt.Figure, np.ndarray]:
    """Two-panel Rhat and ESS diagnostics dashboard.

    Left: histogram of Rhat values with a dashed threshold at 1.01.
    Right: scatter of bulk-ESS vs. tail-ESS with 400-sample threshold lines.
    """
    summ = bayes_result.summary
    if summ is None:
        raise ValueError("No summary table found in BayesianFitResult.")

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # ── Panel A: Rhat histogram ────────────────────────────────────────────
    ax = axes[0]
    try:
        rhats = summ["r_hat"].dropna().values
        ax.hist(rhats, bins=25, color=YEO7_COLORS[2], edgecolor="white",
                linewidth=0.5, alpha=0.85)
        ax.axvline(1.01, color="#d64c2b", lw=1.4, ls="--",
                   label="Rhat = 1.01")
        ax.axvline(1.05, color="#ff8800", lw=1.0, ls=":",
                   label="Rhat = 1.05")
        n_bad = int((rhats >= 1.01).sum())
        ax.text(0.97, 0.97, f"{n_bad} / {len(rhats)}\nparams ≥ 1.01",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color="#d64c2b" if n_bad > 0 else "#3a6fa0")
    except KeyError:
        ax.text(0.5, 0.5, "r_hat column\nnot found",
                transform=ax.transAxes, ha="center", va="center", fontsize=8)

    ax.set_xlabel("$\\hat{R}$", labelpad=4)
    ax.set_ylabel("Parameter count", labelpad=4)
    ax.set_title("R̂ convergence", pad=5)
    ax.legend(fontsize=6.5)
    _despine(ax)

    # ── Panel B: ESS scatter ───────────────────────────────────────────────
    ax2 = axes[1]
    try:
        ess_b = summ["ess_bulk"].dropna().values
        ess_t = summ["ess_tail"].dropna().values
        ax2.scatter(ess_b, ess_t, color=YEO7_COLORS[3], s=18, alpha=0.7,
                    edgecolors="white", linewidths=0.4)
        ax2.axvline(400, color="#d64c2b", lw=1.0, ls="--",
                    label="ESS = 400")
        ax2.axhline(400, color="#d64c2b", lw=1.0, ls="--")
        ax2.set_xlabel("Bulk ESS", labelpad=4)
        ax2.set_ylabel("Tail ESS", labelpad=4)
        ax2.set_title("Effective Sample Size", pad=5)
        ax2.legend(fontsize=6.5)
    except KeyError:
        ax2.text(0.5, 0.5, "ess_bulk / ess_tail\nnot found",
                 transform=ax2.transAxes, ha="center", fontsize=8)
    _despine(ax2)

    fig.suptitle(
        title + (f"  |  {bayes_result.divergences} divergences" if
                  bayes_result.divergences > 0 else "  |  ✓ 0 divergences"),
        fontsize=9, fontweight="semibold",
        color="#d64c2b" if bayes_result.divergences > 0 else "#2a6a30",
    )
    fig.tight_layout()
    return fig, axes


def plot_loo_comparison(
    results_dict: Dict[str, Any],
    figsize: Tuple[float, float] = (5.0, 3.5),
    title: str = "PSIS-LOO model comparison",
) -> Tuple[plt.Figure, plt.Axes]:
    """Horizontal bar chart comparing models by PSIS-LOO ELPD.

    Parameters
    ----------
    results_dict : dict mapping model_name → BayesianFitResult
        All models to compare.
    """
    az    = _require("arviz", "pip install arviz")
    idata = {name: r.idata for name, r in results_dict.items()}
    try:
        cmp = az.compare(idata, ic="loo")
    except Exception as e:
        raise RuntimeError(f"ArviZ model comparison failed: {e}")

    names  = cmp.index.tolist()
    elpds  = cmp["elpd_loo"].values
    ses    = cmp["se"].values
    colors = [YEO7_COLORS[7]] + [YEO7_COLORS[2]] * (len(names) - 1)

    fig, ax = plt.subplots(figsize=figsize)
    y_pos   = np.arange(len(names))
    ax.barh(y_pos, elpds, xerr=ses, color=colors, alpha=0.82,
            edgecolor="white", lw=0.5,
            error_kw={"lw": 1.0, "capsize": 3})

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlabel("ELPD-LOO (higher = better)", labelpad=4)
    ax.set_title(title, pad=6)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  GRAPH THEORY VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_hub_cartography_wheel(
    graph_result,
    gradient_result=None,
    parcellation=None,
    component: int = 0,
    figsize: Tuple[float, float] = (7.0, 7.0),
    title: Optional[str] = None,
    annotate_n: int = 5,
) -> Tuple[plt.Figure, plt.Axes]:
    """Guimerà–Amaral hub cartography wheel — the definitive graph-theory figure.

    Plots every brain region as a point in the participation coefficient (P)
    vs. module-degree z-score (z) space, divided into the four canonical
    quadrants:

    * Non-hubs            (z ≤ 2.5)
    * Provincial hubs     (z > 2.5, P < 0.30)
    * Connector hubs      (z > 2.5, P ∈ [0.30, 0.75))
    * Kinless hubs        (z > 2.5, P ≥ 0.75)

    Each point is coloured by its Yeo-7 network.  If ``gradient_result`` is
    supplied, point *size* is scaled by the region's gradient eccentricity,
    adding a third dimension of information.

    Parameters
    ----------
    graph_result : GraphMetricResult
    gradient_result : GradientResult, optional
        Used to scale point sizes by gradient eccentricity.
    component : int
        Gradient component for eccentricity calculation.
    annotate_n : int
        Number of top hub parcels to label.
    """
    P     = np.asarray(graph_result.participation_coefficient)
    z     = np.asarray(graph_result.module_degree_zscore)
    valid = np.isfinite(P) & np.isfinite(z)

    sizes = np.full(len(P), 18.0)
    if gradient_result is not None:
        G   = gradient_result.gradients[:, :min(3, gradient_result.n_components)]
        ecc = np.sqrt((G ** 2).sum(axis=1))
        if len(ecc) == len(P):
            ecc_n  = (ecc - ecc.min()) / (ecc.ptp() + 1e-12)
            sizes  = 8 + 40 * ecc_n

    if parcellation is not None:
        net_ids = np.asarray(parcellation.network_assignments)
        colors  = yeo_colors(net_ids, alpha=0.82)
    else:
        colors = np.tile([0.4, 0.6, 0.8, 0.82], (len(P), 1))

    fig, ax = plt.subplots(figsize=figsize)

    # Quadrant shading
    z_thr, p_prov, p_kin = 2.5, 0.30, 0.75
    ax.axhline(z_thr, color="#cccccc", lw=0.8, zorder=0)
    ax.axvline(p_prov, color="#cccccc", lw=0.8, ls="--", zorder=0)
    ax.axvline(p_kin,  color="#cccccc", lw=0.8, ls=":",  zorder=0)

    x_lim = (P[valid].min() - 0.05, P[valid].max() + 0.08)
    y_lim = (z[valid].min() - 0.5,  z[valid].max() + 1.0)

    # Quadrant labels (background annotations)
    quad_kw = dict(fontsize=7.5, alpha=0.55, style="italic", ha="center")
    ax.text(p_prov * 0.5, y_lim[1] * 0.90, "Non-hubs", **quad_kw)
    ax.text((p_prov + p_kin) / 2, y_lim[1] * 0.90, "Connector hubs", **quad_kw)
    ax.text((p_kin + x_lim[1]) / 2, y_lim[1] * 0.90, "Kinless hubs", **quad_kw)

    ax.scatter(P[valid], z[valid], c=colors[valid],
               s=sizes[valid], linewidths=0.3, edgecolors="white",
               rasterized=True, zorder=2)

    # Hub classification boundary fill
    for xi in np.linspace(0.0, 1.0, 400):
        # Provincial hubs region (red tint)
        if xi < p_prov:
            ax.axvspan(max(xi, 0), min(xi + 1/400, p_prov),
                       ymin=z_thr / y_lim[1] if y_lim[1] > z_thr else 0,
                       alpha=0.015, color=CLINICAL_PALETTE["ICU"], zorder=0)

    # Annotate top connector hubs
    hub_mask = (z > z_thr) & (P >= p_prov) & (P < p_kin)
    if hub_mask.any():
        top_n   = np.argsort(z * hub_mask)[::-1][:annotate_n]
        for idx in top_n:
            if hub_mask[idx]:
                label = (parcellation.labels[idx] if parcellation is not None
                          and hasattr(parcellation, "labels") else f"P{idx}")
                ax.annotate(
                    label,
                    xy=(P[idx], z[idx]),
                    xytext=(8, 4), textcoords="offset points",
                    fontsize=5.5, color="#333333",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#888888"),
                )

    # Yeo legend
    if parcellation is not None:
        handles = [
            mpatches.Patch(facecolor=YEO7_COLORS.get(n, "#999"),
                           label=YEO7_NAMES.get(n, f"Net{n}"),
                           linewidth=0.4, edgecolor="white")
            for n in sorted(YEO7_COLORS)
        ]
        ax.legend(handles=handles, ncol=2, fontsize=6.5, loc="lower right",
                  framealpha=0.9)

    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_xlabel("Participation coefficient (P)", labelpad=4)
    ax.set_ylabel("Module-degree z-score (z)", labelpad=4)
    ax.set_title(title or "Hub cartography (Guimerà–Amaral, 2005)", pad=7)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_graph_connectome_wheel(
    connectivity_matrix: np.ndarray,
    parcellation=None,
    gradient_result=None,
    component: int = 0,
    threshold_percentile: float = 97.5,
    figsize: Tuple[float, float] = (8.0, 8.0),
    title: Optional[str] = None,
    edge_alpha: float = 0.55,
) -> Tuple[plt.Figure, plt.Axes]:
    """Circular connectome diagram with network-grouped node positions.

    Nodes are arranged in a circle, grouped by Yeo-7 network.  Edge colours
    reflect connection strength (warm = positive, cool = negative); node
    colours reflect gradient score if ``gradient_result`` is supplied,
    otherwise Yeo network colour.  Only edges above ``threshold_percentile``
    are drawn to prevent visual clutter.

    Parameters
    ----------
    connectivity_matrix : np.ndarray, shape (N, N)
    threshold_percentile : float
        Only draw edges above this percentile of absolute weights.
    edge_alpha : float
        Transparency of drawn edges.
    """
    nx = _require("networkx", "pip install networkx")

    W   = np.asarray(connectivity_matrix, dtype=float)
    N   = W.shape[0]
    thr = np.percentile(np.abs(W[W != 0]), threshold_percentile)

    # Assign node positions on a circle, grouped by network
    if parcellation is not None:
        net_ids = np.asarray(parcellation.network_assignments)
        order   = np.argsort(net_ids, kind="stable")
    else:
        order   = np.arange(N)
        net_ids = np.ones(N, dtype=int)

    angles_sorted = np.linspace(0, 2 * np.pi, N, endpoint=False)
    pos = {order[i]: (np.cos(angles_sorted[i]), np.sin(angles_sorted[i]))
           for i in range(N)}

    # Node colours
    if gradient_result is not None:
        g_scores = gradient_result.gradients[:, component]
        g_norm   = (g_scores - g_scores.min()) / (g_scores.ptp() + 1e-12)
        node_cols = [gradient_cmap(component)(g_norm[n]) for n in range(N)]
    else:
        node_cols = [YEO7_COLORS.get(int(net_ids[n]), "#999999")
                     for n in range(N)]

    # Build figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")
    ax.axis("off")

    # Draw edges (below threshold → skip)
    pos_arr = np.array([pos[i] for i in range(N)])
    edge_cmap = LinearSegmentedColormap.from_list(
        "edge", ["#3a6fa0", "#f0f0f0", "#d64c2b"])

    w_abs_max = np.abs(W[W != 0]).max()
    for i in range(N):
        for j in range(i + 1, N):
            if abs(W[i, j]) >= thr:
                weight = W[i, j]
                col    = edge_cmap((weight + w_abs_max) / (2 * w_abs_max))
                xi, yi = pos[i]
                xj, yj = pos[j]
                # Bezier arc toward centre
                ctrl_x = (xi + xj) / 2 * 0.55
                ctrl_y = (yi + yj) / 2 * 0.55
                from matplotlib.path import Path as MPath
                verts = [(xi, yi), (ctrl_x, ctrl_y), (xj, yj)]
                codes = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]
                path  = MPath(verts, codes)
                patch = mpatches.PathPatch(
                    path, facecolor="none",
                    edgecolor=(*col[:3], edge_alpha),
                    lw=max(0.2, abs(weight) / w_abs_max * 1.5),
                    zorder=1,
                )
                ax.add_patch(patch)

    # Draw nodes
    for n in range(N):
        x, y = pos[n]
        ax.scatter([x], [y], color=[node_cols[n]], s=35, zorder=4,
                   edgecolors="white", linewidths=0.5)

    # Network arc labels (coloured)
    if parcellation is not None:
        for net in np.unique(net_ids):
            net_mask = net_ids == net
            net_idxs = np.where(net_mask)[0]
            a_start  = angles_sorted[np.where(order == net_idxs[0])[0][0]]
            a_end    = angles_sorted[np.where(order == net_idxs[-1])[0][0]]
            a_mid    = (a_start + a_end) / 2
            r_label  = 1.12
            ax.text(
                r_label * np.cos(a_mid), r_label * np.sin(a_mid),
                YEO7_NAMES.get(int(net), f"N{net}"),
                ha="center", va="center", fontsize=6.5,
                fontweight="semibold",
                color=YEO7_COLORS.get(int(net), "#999999"),
            )

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_title(title or "Connectome wheel",
                 fontsize=11, fontweight="semibold", pad=8)
    fig.tight_layout()
    return fig, ax


def plot_participation_zscore_scatter(
    graph_result,
    parcellation=None,
    gradient_result=None,
    component: int = 0,
    figsize: Tuple[float, float] = (5.5, 4.5),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Participation coefficient vs. module-degree z-score coloured by gradient.

    If ``gradient_result`` is supplied, each point is coloured by the region's
    position on gradient component *k*, revealing how gradient architecture
    maps onto hub topology.
    """
    P = np.asarray(graph_result.participation_coefficient)
    z = np.asarray(graph_result.module_degree_zscore)
    valid = np.isfinite(P) & np.isfinite(z)

    fig, ax = plt.subplots(figsize=figsize)

    if gradient_result is not None and gradient_result.gradients.shape[0] == len(P):
        g_scores = gradient_result.gradients[valid, component]
        g_norm   = (g_scores - g_scores.min()) / (g_scores.ptp() + 1e-12)
        colors   = gradient_cmap(component)(g_norm)
        sm = ScalarMappable(
            cmap=gradient_cmap(component),
            norm=Normalize(gradient_result.gradients[:, component].min(),
                           gradient_result.gradients[:, component].max())
        )
        sm.set_array([])
        _add_colorbar(ax, sm, label=f"G{component+1} score")
    else:
        colors = yeo_colors(
            np.asarray(parcellation.network_assignments)[valid]
            if parcellation else np.ones(valid.sum(), dtype=int), alpha=0.78
        )

    ax.scatter(P[valid], z[valid], c=colors, s=20,
               linewidths=0.3, edgecolors="white", rasterized=True)
    ax.axhline(2.5, color="#888888", lw=0.8, ls="--", alpha=0.7)
    ax.axvline(0.30, color="#888888", lw=0.8, ls="--", alpha=0.7)
    ax.axvline(0.75, color="#aaaaaa", lw=0.7, ls=":", alpha=0.7)

    ax.set_xlabel("Participation coefficient (P)", labelpad=4)
    ax.set_ylabel("Module-degree z-score (z)", labelpad=4)
    ax.set_title(title or "Participation vs. z-score", pad=6)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  MACHINE LEARNING & SHAP VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_shap_beeswarm(
    ml_result,
    max_features: int = 20,
    figsize: Tuple[float, float] = (7.0, 6.0),
    title: str = "SHAP feature importance (beeswarm)",
    use_shap_lib: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """SHAP beeswarm plot showing feature-level importance and directionality.

    Uses the official SHAP library if available (``use_shap_lib=True``), but
    falls back to a hand-crafted matplotlib beeswarm that follows the same
    visual grammar (colour = feature value magnitude, x-axis = SHAP value).

    Parameters
    ----------
    ml_result : MLResult
        Must have populated ``.shap_values`` and ``.feature_names``.
    max_features : int
        Maximum number of features to display (top by mean |SHAP|).
    """
    if ml_result.shap_values is None:
        raise ValueError("MLResult.shap_values is None. Re-run with compute_shap=True.")

    sv    = np.asarray(ml_result.shap_values)           # (n_subjects, n_features)
    names = ml_result.feature_names or [f"f{i}" for i in range(sv.shape[1])]
    imp   = np.abs(sv).mean(axis=0)
    top_k = np.argsort(imp)[::-1][:max_features]

    # SHAP library beeswarm
    if use_shap_lib:
        shap_lib = _try_import("shap")
        if shap_lib is not None:
            fig = plt.figure(figsize=figsize)
            shap_lib.summary_plot(
                sv[:, top_k],
                feature_names=[names[i] for i in top_k],
                plot_type="dot",
                show=False,
                max_display=max_features,
                color_bar=True,
            )
            ax = plt.gca()
            if title:
                ax.set_title(title, pad=6, fontsize=10, fontweight="semibold")
            fig.tight_layout()
            return fig, ax

    # Fallback: hand-crafted beeswarm
    sv_top  = sv[:, top_k]
    names_t = [names[i] for i in top_k]
    n_feat  = len(top_k)
    n_sub   = sv.shape[0]

    # Feature values for colouring (normalised to [0,1])
    # Use the actual feature matrix if available (not always present in MLResult)
    fv_norm = np.abs(sv_top) / (np.abs(sv_top).max(axis=0, keepdims=True) + 1e-12)

    fig, ax = plt.subplots(figsize=figsize)
    cmap    = mpl.cm.get_cmap("bwr")

    for fi_rank in range(n_feat):
        y_base  = n_feat - 1 - fi_rank
        shap_v  = sv_top[:, fi_rank]
        fv_col  = fv_norm[:, fi_rank]

        # Bee spreading: sort by SHAP value and jitter y
        sort_idx  = np.argsort(shap_v)
        y_jitter  = np.linspace(-0.3, 0.3, n_sub)
        colors_pt = cmap(fv_col[sort_idx])

        ax.scatter(
            shap_v[sort_idx],
            y_base + y_jitter,
            c=colors_pt, s=15, linewidths=0.0,
            rasterized=True, zorder=2, alpha=0.85,
        )

    ax.axvline(0, color="#555555", lw=0.8, zorder=1)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels(names_t[::-1], fontsize=6.5)
    ax.set_xlabel("SHAP value (impact on model output)", labelpad=4)
    ax.set_title(title, pad=6)
    ax.grid(axis="x", color="#eeeeee", lw=0.5)

    sm = ScalarMappable(cmap=cmap, norm=Normalize(0, 1))
    sm.set_array([])
    cbar = _add_colorbar(ax, sm, label="Feature value magnitude",
                          orientation="vertical", shrink=0.5)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_umap_embedding(
    ml_result_or_X: Any,
    labels: Optional[np.ndarray] = None,
    color_by: Optional[np.ndarray] = None,
    label_names: Optional[Dict[int, str]] = None,
    n_neighbors: int = 8,
    min_dist: float = 0.2,
    metric: str = "euclidean",
    random_state: int = 42,
    figsize: Tuple[float, float] = (5.5, 4.5),
    title: str = "UMAP embedding of gradient features",
    ax: Optional[plt.Axes] = None,
    draw_hulls: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """2-D UMAP embedding of gradient feature matrices.

    Each point is a subject.  If ``labels`` is provided, points are coloured
    by class (ICU vs. control).  Convex hulls are drawn around each class
    when ``draw_hulls=True``.  If ``color_by`` is provided (a continuous
    variable, e.g., SOFA score), colour encodes that variable.

    Parameters
    ----------
    ml_result_or_X : MLResult or np.ndarray
        Either an :class:`~baybraingrads.ml.MLResult` (uses ``.feature_matrix``)
        or a raw feature matrix of shape (n_subjects, n_features).
    labels : array-like, shape (n_subjects,), optional
        Integer class labels for colouring.
    color_by : array-like, shape (n_subjects,), optional
        Continuous variable for continuous colour mapping.
    draw_hulls : bool
        Draw convex hull around each discrete class.
    """
    umap_mod = _require("umap", "pip install umap-learn")

    # Extract feature matrix
    if hasattr(ml_result_or_X, "X"):
        X = np.asarray(ml_result_or_X.X, dtype=float)
    else:
        X = np.asarray(ml_result_or_X, dtype=float)

    reducer  = umap_mod.UMAP(
        n_neighbors  = n_neighbors,
        min_dist     = min_dist,
        metric       = metric,
        random_state = random_state,
        verbose      = False,
    )
    embed = reducer.fit_transform(X)

    fig, ax = (plt.subplots(figsize=figsize) if ax is None else (plt.gcf(), ax))

    if color_by is not None:
        cv   = np.asarray(color_by, dtype=float)
        norm = Normalize(cv.min(), cv.max())
        cols = plt.cm.viridis(norm(cv))
        sc   = ax.scatter(embed[:, 0], embed[:, 1], c=cols, s=35,
                          edgecolors="white", linewidths=0.5, rasterized=True)
        sm = ScalarMappable(cmap="viridis", norm=norm)
        sm.set_array([])
        _add_colorbar(ax, sm, label="Color variable")

    elif labels is not None:
        lbl = np.asarray(labels)
        unique_lbs = np.unique(lbl)
        palette    = [CLINICAL_PALETTE.get("ICU"),
                      CLINICAL_PALETTE.get("Control"),
                      YEO7_COLORS[3], YEO7_COLORS[6]]
        for ci, cls in enumerate(unique_lbs):
            mask  = lbl == cls
            col   = palette[ci % len(palette)]
            name  = label_names.get(int(cls), f"Class {cls}") if label_names else f"Class {cls}"
            ax.scatter(embed[mask, 0], embed[mask, 1], color=col, s=40,
                       edgecolors="white", linewidths=0.5, label=name,
                       rasterized=True, alpha=0.88)

            # Convex hull
            if draw_hulls and mask.sum() >= 4:
                try:
                    from scipy.spatial import ConvexHull
                    hull  = ConvexHull(embed[mask])
                    verts = embed[mask][np.append(hull.vertices, hull.vertices[0])]
                    ax.fill(verts[:, 0], verts[:, 1],
                             color=col, alpha=0.10, zorder=0)
                    ax.plot(verts[:, 0], verts[:, 1],
                             color=col, lw=1.0, alpha=0.5, ls="--")
                except Exception:
                    pass
        ax.legend(fontsize=7.5, framealpha=0.9)
    else:
        ax.scatter(embed[:, 0], embed[:, 1], color=YEO7_COLORS[7], s=30,
                   edgecolors="white", linewidths=0.5, rasterized=True)

    ax.set_xlabel("UMAP-1", labelpad=4)
    ax.set_ylabel("UMAP-2", labelpad=4)
    ax.set_title(title, pad=6)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_cv_performance(
    ml_result,
    figsize: Tuple[float, float] = (5.0, 3.8),
    title: str = "Cross-validation performance",
    show_permutation: bool = True,
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Distribution of nested-CV scores with permutation null overlay.

    Shows the true CV score distribution as a KDE/histogram, and optionally
    overlays the permutation null distribution to visualise statistical
    significance directly.
    """
    fig, ax = (plt.subplots(figsize=figsize) if ax is None else (plt.gcf(), ax))

    scores = np.asarray(ml_result.scores)

    # True score distribution
    if len(scores) >= 10:
        kde  = gaussian_kde(scores, bw_method=0.4)
        xs   = np.linspace(scores.min() - 0.05, scores.max() + 0.05, 300)
        ax.fill_between(xs, kde(xs), alpha=0.45,
                        color=CLINICAL_PALETTE["ICU"], label="True CV")
        ax.plot(xs, kde(xs), color=CLINICAL_PALETTE["ICU"], lw=1.8)
    else:
        ax.hist(scores, bins=15, density=True,
                color=CLINICAL_PALETTE["ICU"], alpha=0.7, label="True CV",
                edgecolor="white", lw=0.5)

    # Permutation null
    if show_permutation and ml_result.permutation_null is not None:
        pnull = np.asarray(ml_result.permutation_null)
        if len(pnull) >= 10:
            kde_p = gaussian_kde(pnull, bw_method=0.4)
            xp    = np.linspace(pnull.min() - 0.05, pnull.max() + 0.05, 300)
            ax.fill_between(xp, kde_p(xp), alpha=0.30,
                            color=CLINICAL_PALETTE["Control"], label="Permutation null")
            ax.plot(xp, kde_p(xp), color=CLINICAL_PALETTE["Control"],
                    lw=1.4, ls="--")

    ax.axvline(ml_result.mean_score, color=CLINICAL_PALETTE["ICU"],
               lw=1.8, ls="-", zorder=4,
               label=f"Mean = {ml_result.mean_score:.3f}")

    if ml_result.ci_95 is not None:
        ax.axvspan(*ml_result.ci_95, color=CLINICAL_PALETTE["ICU"],
                   alpha=0.12, label="95% CI")

    if ml_result.permutation_p is not None:
        ax.text(0.97, 0.96,
                f"p$_{{perm}}$ = {ml_result.permutation_p:.3g}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3",
                          fc="white", ec="#cccccc", lw=0.6))

    ax.set_xlabel("Balanced accuracy", labelpad=4)
    ax.set_ylabel("Density", labelpad=4)
    ax.set_title(title, pad=6)
    ax.legend(fontsize=7, loc="upper left")
    _despine(ax)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  HIPPOCAMPAL VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_hippocampal_flatmap(
    hippocampal_result,
    component: int = 0,
    cmap: Optional[Any] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    figsize: Tuple[float, float] = (8.5, 3.5),
    title: Optional[str] = None,
    show_subfields: bool = True,
    hemi: str = "left",
) -> Tuple[plt.Figure, plt.Axes]:
    """Unfolded hippocampus flatmap with gradient overlay.

    Plots the gradient scores from a :class:`~baybraingrads.hippocampal.
    HippocampalGradientResult` on the unfolded hippocampal surface, oriented
    with the anterior pole on the left and the posterior on the right.
    Subfield boundaries (CA1, CA2-3, CA4-DG, subiculum) are overlaid as
    thin white contour lines.

    Parameters
    ----------
    hippocampal_result : HippocampalGradientResult
    component : int
        Gradient component to display.
    show_subfields : bool
        Overlay subfield annotation boundaries.
    hemi : {'left', 'right'}
    """
    if hasattr(hippocampal_result, "gradients"):
        g_scores = hippocampal_result.gradients[:, component]
    else:
        raise ValueError(
            "hippocampal_result must have a .gradients attribute. "
            "Pass a HippocampalGradientResult."
        )

    cmap = cmap or gradient_cmap(component)
    vlim = np.abs(g_scores).max()
    vmin = vmin if vmin is not None else -vlim
    vmax = vmax if vmax is not None else  vlim

    surf = getattr(hippocampal_result, f"surface_{hemi}", None)
    if surf is None:
        # Fallback: create a synthetic flatmap from the gradient scores
        n_ap = int(np.ceil(np.sqrt(len(g_scores))))
        n_pd = int(np.ceil(len(g_scores) / n_ap))
        G2d  = np.full((n_ap, n_pd), np.nan)
        G2d.ravel()[:len(g_scores)] = g_scores

        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(
            G2d.T, cmap=cmap, vmin=vmin, vmax=vmax,
            origin="lower", aspect="auto",
            interpolation="bilinear",
        )
        ax.set_xlabel(f"← Anterior  ·  Posterior →", labelpad=4)
        ax.set_ylabel("← Proximal  ·  Distal →", labelpad=4)
    else:
        # Proper surface rendering via nilearn or pyvista
        nl = _try_import("nilearn")
        if nl is not None:
            fig = plt.figure(figsize=figsize)
            ax  = fig.add_subplot(111)
            # Simplified: show AP axis profile
            ap_coord = getattr(hippocampal_result, "ap_coordinate", None)
            if ap_coord is not None:
                ap = np.asarray(ap_coord)
                valid = np.isfinite(ap) & np.isfinite(g_scores)
                ax.scatter(ap[valid], g_scores[valid],
                           c=g_scores[valid], cmap=cmap, vmin=vmin, vmax=vmax,
                           s=15, alpha=0.75, edgecolors="white", lw=0.3)
                ax.set_xlabel("Anterior – Posterior axis", labelpad=4)
                ax.set_ylabel(f"G{component+1} hippocampal score", labelpad=4)
            else:
                ax.text(0.5, 0.5, "(Surface not available;\npass a HippocampalSurface)",
                        ha="center", va="center", transform=ax.transAxes)
        else:
            fig, ax = plt.subplots(figsize=figsize)
            ax.plot(g_scores, color=gradient_cmap(component)(0.7), lw=1.5)
            ax.set_xlabel("Hippocampal vertex index")
            ax.set_ylabel(f"G{component+1} gradient score")

    im_proxy = ScalarMappable(cmap=cmap, norm=Normalize(vmin, vmax))
    im_proxy.set_array([])
    _add_colorbar(ax, im_proxy, label=f"G{component+1}", shrink=0.7)
    ax.set_title(
        title or f"Hippocampal gradient G{component+1} — {hemi} hemisphere",
        pad=7
    )
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_ap_axis_profile(
    hippocampal_result,
    components: List[int] = (0, 1),
    parcellation=None,
    figsize: Tuple[float, float] = (5.5, 3.5),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Line plot of mean gradient score along the anterior–posterior axis.

    Bins vertices along the AP axis and plots mean ± SEM of gradient score
    within each bin, revealing the hippocampal gradient topography.
    """
    ap = getattr(hippocampal_result, "ap_coordinate", None)
    if ap is None:
        raise ValueError(
            "hippocampal_result.ap_coordinate is None. "
            "Use a HippocampalGradientResult with AP axis computed."
        )

    ap_arr = np.asarray(ap)
    n_bins = 20
    bins   = np.linspace(np.nanmin(ap_arr), np.nanmax(ap_arr), n_bins + 1)
    x_mid  = (bins[:-1] + bins[1:]) / 2

    fig, ax = plt.subplots(figsize=figsize)
    palette = [_G1_CMAP(0.75), _G2_CMAP(0.75), _G3_CMAP(0.75)]

    for ci_idx, comp in enumerate(components):
        g_scores = hippocampal_result.gradients[:, comp]
        means, sems = [], []
        for b in range(n_bins):
            mask = (ap_arr >= bins[b]) & (ap_arr < bins[b + 1])
            v    = g_scores[mask]
            if len(v) > 0:
                means.append(v.mean())
                sems.append(v.std() / np.sqrt(len(v) + 1e-12))
            else:
                means.append(np.nan)
                sems.append(np.nan)
        means = np.array(means)
        sems  = np.array(sems)
        valid = np.isfinite(means)
        col   = palette[comp % len(palette)]

        ax.plot(x_mid[valid], means[valid], color=col, lw=2.0,
                label=f"G{comp+1}")
        ax.fill_between(x_mid[valid],
                        means[valid] - sems[valid],
                        means[valid] + sems[valid],
                        color=col, alpha=0.25)

    ax.axhline(0, color="#888888", lw=0.6, ls="--")
    ax.set_xlabel("Anterior  ←    AP axis    →  Posterior", labelpad=4)
    ax.set_ylabel("Gradient score (mean ± SEM)", labelpad=4)
    ax.set_title(title or "Hippocampal AP gradient profile", pad=6)
    ax.legend(fontsize=7.5)
    _despine(ax)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  COMPOSITE MULTI-PANEL FIGURES (Nature / Science level)
# ─────────────────────────────────────────────────────────────────────────────

def figure_gradient_overview(
    gradient_result,
    individual_results: Optional[List[Any]] = None,
    parcellation=None,
    lambdas: Optional[np.ndarray] = None,
    fsaverage: str = "fsaverage5",
    figsize: Tuple[float, float] = (14.0, 10.0),
    suptitle: str = "Brain gradient organisation",
) -> plt.Figure:
    """Four-panel gradient overview figure — ready for Figure 1.

    Panel A : G1 brain map (lateral + medial views, nilearn).
    Panel B : Scree plot showing variance explained.
    Panel C : Gradient scatter (G1 × G2) coloured by Yeo-7 network.
    Panel D : Network radar / polar chart with brain inset.

    All panels are styled consistently and share the BayBrainGrads colour
    conventions.  This figure is designed to be the opening figure of a
    gradient paper, summarising the entire analytical output in one panel.

    Parameters
    ----------
    gradient_result : GradientResult
        Group-mean gradient result.
    individual_results : list of GradientResult, optional
        Individual-subject results shown as density contours in panel C.
    parcellation : ParcellationInfo, optional
        Provides network labels and assignments.
    lambdas : np.ndarray, optional
        Eigenvalues for panel B.  If None, uses gradient_result.lambdas.
    """
    set_publication_style()
    fig = plt.figure(figsize=figsize, facecolor="white")

    # Complex GridSpec layout
    gs_outer = GridSpec(
        2, 2, figure=fig,
        hspace=0.38, wspace=0.30,
        left=0.06, right=0.97, top=0.93, bottom=0.06
    )

    # ── Panel A: G1 brain map ────────────────────────────────────────────
    ax_brain_l = fig.add_subplot(gs_outer[0, 0])
    ax_brain_l.axis("off")
    ax_brain_l.set_title("A  Gradient G1", fontsize=9,
                          fontweight="semibold", loc="left", pad=4)

    # Try nilearn surface plot; graceful fallback
    nl = _try_import("nilearn")
    if nl is not None:
        try:
            from nilearn import datasets, plotting
            fsavg   = datasets.fetch_surf_fsaverage(fsaverage)
            g_scores = gradient_result.gradients[:, 0]
            vlim     = np.percentile(np.abs(g_scores), 95)
            # Sub-figure for brain
            ax_sub = ax_brain_l.inset_axes([0, 0, 1, 1])
            plotting.plot_surf_stat_map(
                fsavg["infl_left"], g_scores,
                hemi="left", view="lateral",
                cmap=_G1_CMAP, vmin=-vlim, vmax=vlim,
                colorbar=False, bg_map=fsavg["sulc_left"],
                axes=ax_sub, alpha=0.92,
            )
        except Exception:
            _draw_gradient_fallback_panel(ax_brain_l, gradient_result, 0)
    else:
        _draw_gradient_fallback_panel(ax_brain_l, gradient_result, 0)

    # ── Panel B: Scree ────────────────────────────────────────────────────
    ax_scree = fig.add_subplot(gs_outer[0, 1])
    lams = lambdas if lambdas is not None else getattr(gradient_result, "lambdas", None)
    if lams is not None:
        plot_scree(lams, n_selected=min(3, len(lams)), ax=ax_scree, title="")
        ax_scree.set_title("B  Variance explained (scree)", fontsize=9,
                            fontweight="semibold", loc="left", pad=4)
    else:
        ax_scree.text(0.5, 0.5, "(lambdas not provided)",
                      ha="center", va="center", transform=ax_scree.transAxes,
                      fontsize=8, color="#aaaaaa")
        ax_scree.set_title("B  Scree plot", fontsize=9,
                            fontweight="semibold", loc="left", pad=4)

    # ── Panel C: Gradient scatter ─────────────────────────────────────────
    ax_scatter = fig.add_subplot(gs_outer[1, 0])
    plot_gradient_scatter(
        gradient_result, parcellation,
        components=(0, 1), color_by="network",
        density_contours=True, legend=True, ax=ax_scatter, title=""
    )
    ax_scatter.set_title("C  G1 × G2 gradient space", fontsize=9,
                          fontweight="semibold", loc="left", pad=4)

    # ── Panel D: Polar brain ──────────────────────────────────────────────
    if parcellation is not None:
        ax_polar = fig.add_subplot(gs_outer[1, 1], polar=True)
        net_ids   = np.asarray(parcellation.network_assignments)
        unique    = sorted(np.unique(net_ids).tolist())
        net_names = [YEO7_NAMES.get(n, f"Net{n}") for n in unique]
        means     = np.array([
            gradient_result.gradients[net_ids == n, 0].mean() for n in unique
        ])
        v_min, v_max = means.min(), means.max()
        norm_m = (means - v_min) / (v_max - v_min + 1e-12)
        angles = np.linspace(0, 2 * np.pi, len(unique), endpoint=False)
        angles_c = np.append(angles, angles[0])
        norm_mc  = np.append(norm_m, norm_m[0])
        ax_polar.plot(angles_c, norm_mc,
                      color=CLINICAL_PALETTE["Control"], lw=2.0)
        ax_polar.fill(angles_c, norm_mc,
                      color=CLINICAL_PALETTE["Control"], alpha=0.30)
        for i, (a, n) in enumerate(zip(angles, unique)):
            col = YEO7_COLORS.get(n, "#999")
            ax_polar.scatter([a], [norm_m[i]], color=col, s=55, zorder=5,
                             edgecolors="white", linewidths=0.8)
            ax_polar.annotate(net_names[i], xy=(a, 1.12), fontsize=6.5,
                               color=col, fontweight="semibold", ha="center")
        for r in [0.25, 0.50, 0.75]:
            ring_a = np.linspace(0, 2 * np.pi, 200)
            ax_polar.plot(ring_a, [r] * 200, color="#dddddd", lw=0.5)
        ax_polar.set_xticks([])
        ax_polar.set_yticks([])
        ax_polar.set_ylim(0, 1.25)
        ax_polar.spines["polar"].set_visible(False)
        ax_polar.set_title("D  Network G1 profiles", fontsize=9,
                            fontweight="semibold", loc="left", pad=14)
    else:
        ax_other = fig.add_subplot(gs_outer[1, 1])
        plot_gradient_scatter_3d(gradient_result, parcellation, figsize=(1, 1))
        ax_other.text(0.5, 0.5, "(pass parcellation for\npolar brain plot)",
                      ha="center", va="center", transform=ax_other.transAxes,
                      fontsize=8, color="#aaaaaa")
        ax_other.set_title("D  Gradient space (3D)", fontsize=9,
                            fontweight="semibold", loc="left", pad=4)

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.97,
                 color="#111111")
    return fig


def figure_clinical_comparison(
    reference_gradient,
    clinical_gradient,
    normative_result=None,
    bayes_result=None,
    parcellation=None,
    reference_label: str = "Control",
    clinical_label: str = "ICU",
    figsize: Tuple[float, float] = (14.0, 9.0),
    suptitle: str = "Gradient alterations — clinical comparison",
) -> plt.Figure:
    """Three-row clinical comparison figure — Figure 2 or 3 of a typical paper.

    Row 1 : Gradient scatter overlaying both groups + network bar chart (G1).
    Row 2 : Normative Z-score heatmap (subjects × parcels).
    Row 3 : Bayesian posterior forest plot (network differences).

    This figure captures the complete analytical story: where the clinical
    group sits in gradient space (row 1), which parcels deviate from normative
    expectations (row 2), and which differences survive rigorous Bayesian
    inference with full uncertainty quantification (row 3).
    """
    set_publication_style()
    fig = plt.figure(figsize=figsize, facecolor="white")
    gs  = GridSpec(
        3, 2, figure=fig,
        hspace=0.42, wspace=0.32,
        left=0.07, right=0.97, top=0.93, bottom=0.05,
        height_ratios=[1.0, 0.9, 1.0],
    )

    # ── Row 1: Gradient scatter ────────────────────────────────────────────
    ax_sc = fig.add_subplot(gs[0, 0])
    for idx, (gres, label, col) in enumerate(zip(
        [reference_gradient, clinical_gradient],
        [reference_label, clinical_label],
        [CLINICAL_PALETTE["Control"], CLINICAL_PALETTE["ICU"]],
    )):
        x = gres.gradients[:, 0]
        y = gres.gradients[:, 1]
        ax_sc.scatter(x, y, color=col, s=15, alpha=0.65,
                      edgecolors="white", lw=0.2, label=label,
                      marker="o" if idx == 0 else "^", rasterized=True)
    ax_sc.legend(fontsize=7, framealpha=0.9)
    ax_sc.set_xlabel("G1", labelpad=3)
    ax_sc.set_ylabel("G2", labelpad=3)
    ax_sc.set_title("A  Gradient space — group comparison",
                    fontsize=9, fontweight="semibold", loc="left", pad=4)
    _add_origin_lines(ax_sc)
    _despine(ax_sc)

    # Network bar
    if parcellation is not None:
        ax_bar = fig.add_subplot(gs[0, 1])
        net_ids = np.asarray(parcellation.network_assignments)
        unique  = sorted(np.unique(net_ids).tolist())
        for ni, net in enumerate(unique):
            col_n   = YEO7_COLORS.get(net, "#999")
            mask    = net_ids == net
            ref_m   = reference_gradient.gradients[mask, 0].mean()
            clin_m  = clinical_gradient.gradients[mask, 0].mean()
            w       = 0.38
            ax_bar.bar(ni - w/2, ref_m, w, color=col_n, alpha=0.85,
                       edgecolor="white", lw=0.5)
            ax_bar.bar(ni + w/2, clin_m, w, color=col_n, alpha=0.40,
                       edgecolor=col_n, lw=0.6, hatch="//")
        ax_bar.axhline(0, color="#555", lw=0.6)
        ax_bar.set_xticks(range(len(unique)))
        ax_bar.set_xticklabels(
            [YEO7_NAMES.get(n, f"N{n}") for n in unique],
            rotation=38, ha="right", fontsize=6
        )
        ax_bar.set_ylabel("Mean G1 score", labelpad=3)
        ax_bar.set_title("B  Per-network G1 scores",
                         fontsize=9, fontweight="semibold", loc="left", pad=4)
        _despine(ax_bar)
        solid = mpatches.Patch(facecolor=YEO7_COLORS[7], alpha=0.85,
                               label=reference_label)
        hatch = mpatches.Patch(facecolor=YEO7_COLORS[7], alpha=0.40,
                               hatch="//", edgecolor=YEO7_COLORS[7],
                               label=clinical_label)
        ax_bar.legend(handles=[solid, hatch], fontsize=6.5, loc="best")

    # ── Row 2: Normative heatmap ───────────────────────────────────────────
    if normative_result is not None:
        ax_hm = fig.add_subplot(gs[1, :])
        plot_normative_deviation_heatmap(
            normative_result, parcellation=parcellation,
            figsize=(1, 1), title=""
        )
        # Re-draw on the correct axis (function creates its own figure; embed)
        Z   = normative_result.z_scores
        ord_p = (np.argsort(parcellation.network_assignments)
                 if parcellation is not None else np.arange(Z.shape[1]))
        Z_s = np.clip(Z[:, ord_p], -4, 4)
        im  = ax_hm.imshow(Z_s, aspect="auto", cmap=_ZMAP_CMAP,
                           vmin=-4, vmax=4, interpolation="nearest")
        _add_colorbar(ax_hm, im, label="Z-score", shrink=0.5)
        ax_hm.set_xlabel("Parcel (sorted by network)")
        ax_hm.set_ylabel("Subject")
        ax_hm.set_title("C  Normative Z-score deviation map",
                        fontsize=9, fontweight="semibold", loc="left", pad=4)
        if normative_result.subject_ids:
            ax_hm.set_yticks(range(normative_result.n_subjects))
            ax_hm.set_yticklabels(normative_result.subject_ids, fontsize=5)
    else:
        ax_hm = fig.add_subplot(gs[1, :])
        ax_hm.text(0.5, 0.5, "(pass normative_result for\nZ-score heatmap)",
                   ha="center", va="center", transform=ax_hm.transAxes,
                   fontsize=9, color="#aaaaaa")
        ax_hm.set_title("C  Normative Z-score deviation",
                        fontsize=9, fontweight="semibold", loc="left", pad=4)
        ax_hm.axis("off")

    # ── Row 3: Bayesian forest ─────────────────────────────────────────────
    if bayes_result is not None:
        ax_forest = fig.add_subplot(gs[2, :])
        try:
            _var = "delta_net"
            plot_bayesian_forest(
                bayes_result, var_name=_var,
                hdi_prob=0.89, ax=ax_forest, title=""
            )
            ax_forest.set_title(
                "D  Bayesian network differences (89% HDI)",
                fontsize=9, fontweight="semibold", loc="left", pad=4,
            )
        except Exception:
            ax_forest.text(0.5, 0.5,
                           "(Bayesian forest plot unavailable;\ncheck model type)",
                           ha="center", va="center",
                           transform=ax_forest.transAxes, fontsize=8)
            ax_forest.axis("off")
    else:
        ax_forest = fig.add_subplot(gs[2, :])
        ax_forest.text(0.5, 0.5, "(pass bayes_result for forest plot)",
                       ha="center", va="center", transform=ax_forest.transAxes,
                       fontsize=9, color="#aaaaaa")
        ax_forest.axis("off")

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.97)
    return fig


def figure_ml_summary(
    ml_result,
    gradient_result=None,
    parcellation=None,
    figsize: Tuple[float, float] = (12.0, 9.0),
    suptitle: str = "Machine learning — gradient classification",
) -> plt.Figure:
    """Four-panel ML summary figure (Figure 4 / supplementary).

    Panel A : CV performance distribution + permutation null.
    Panel B : SHAP beeswarm (top-20 features).
    Panel C : UMAP embedding coloured by class.
    Panel D : SHAP brain map (placeholder / nilearn surface).
    """
    set_publication_style()
    fig = plt.figure(figsize=figsize, facecolor="white")
    gs  = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.32,
                   left=0.07, right=0.97, top=0.92, bottom=0.06)

    # A
    ax_cv = fig.add_subplot(gs[0, 0])
    plot_cv_performance(ml_result, ax=ax_cv, title="")
    ax_cv.set_title("A  Nested-CV performance",
                    fontsize=9, fontweight="semibold", loc="left", pad=4)

    # B
    ax_shap = fig.add_subplot(gs[0, 1])
    if ml_result.shap_values is not None:
        try:
            plot_shap_beeswarm(ml_result, ax=ax_shap, max_features=15,
                               title="", use_shap_lib=False)
            ax_shap.set_title("B  SHAP feature importance",
                              fontsize=9, fontweight="semibold", loc="left", pad=4)
        except Exception:
            ax_shap.text(0.5, 0.5, "(SHAP unavailable)", ha="center",
                         va="center", transform=ax_shap.transAxes, fontsize=8)
    else:
        ax_shap.text(0.5, 0.5, "(SHAP values not computed)",
                     ha="center", va="center", transform=ax_shap.transAxes, fontsize=8)

    # C — UMAP
    ax_umap = fig.add_subplot(gs[1, 0])
    if hasattr(ml_result, "X") or hasattr(ml_result, "feature_matrix"):
        X = (ml_result.feature_matrix.X if hasattr(ml_result, "feature_matrix")
             else None)
        if X is not None:
            try:
                plot_umap_embedding(
                    X,
                    labels     = getattr(ml_result, "labels", None),
                    label_names= {0: "Control", 1: "ICU"},
                    ax         = ax_umap,
                    title      = "",
                )
            except Exception:
                ax_umap.text(0.5, 0.5, "(UMAP failed)", ha="center",
                             va="center", transform=ax_umap.transAxes, fontsize=8)
        else:
            ax_umap.text(0.5, 0.5, "(pass feature_matrix for UMAP)",
                         ha="center", va="center",
                         transform=ax_umap.transAxes, fontsize=8)
    ax_umap.set_title("C  UMAP embedding of gradient features",
                      fontsize=9, fontweight="semibold", loc="left", pad=4)

    # D — SHAP brain map
    ax_smap = fig.add_subplot(gs[1, 1])
    if (ml_result.feature_importances is not None and gradient_result is not None
            and parcellation is not None):
        try:
            fi = np.asarray(ml_result.feature_importances)
            n_parcels = gradient_result.gradients.shape[0]
            if len(fi) >= n_parcels:
                map_arr = fi[:n_parcels]
            else:
                map_arr = np.zeros(n_parcels)
                map_arr[:len(fi)] = fi
            norm_fi = (map_arr - map_arr.min()) / (map_arr.ptp() + 1e-12)
            net_ids = np.asarray(parcellation.network_assignments)
            order   = np.argsort(net_ids)
            ax_smap.bar(np.arange(n_parcels), norm_fi[order],
                        color=[YEO7_COLORS.get(int(net_ids[i]), "#999")
                               for i in order],
                        edgecolor="none", width=1.0)
            ax_smap.set_xlabel("Parcel (sorted by network)")
            ax_smap.set_ylabel("Norm. SHAP importance")
        except Exception:
            ax_smap.text(0.5, 0.5, "(SHAP brain map failed)",
                         ha="center", va="center",
                         transform=ax_smap.transAxes, fontsize=8)
    else:
        ax_smap.text(0.5, 0.5, "(pass gradient_result + parcellation\nfor SHAP brain map)",
                     ha="center", va="center",
                     transform=ax_smap.transAxes, fontsize=8, color="#aaaaaa")
    ax_smap.set_title("D  SHAP importance brain map",
                      fontsize=9, fontweight="semibold", loc="left", pad=4)
    _despine(ax_smap)

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.97)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# ██  SUPPLEMENTARY / SPECIAL PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_gradient_group_comparison_maps(
    reference_gradient,
    clinical_gradient,
    parcellation=None,
    component: int = 0,
    fsaverage: str = "fsaverage5",
    figsize: Tuple[float, float] = (12.0, 4.0),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, Any]:
    """Side-by-side brain maps: reference vs. clinical gradient, and difference.

    Three panels: reference group gradient, clinical gradient, and their
    difference map (clinical − reference).  Particularly useful for
    identifying spatial patterns of gradient disruption.
    """
    G_ref  = reference_gradient.gradients[:, component]
    G_clin = clinical_gradient.gradients[:, component]
    G_diff = G_clin - G_ref

    nl = _try_import("nilearn")
    if nl is None:
        # Fallback: simple bar charts
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        labels = [f"Reference (G{component+1})",
                  f"Clinical (G{component+1})",
                  "Difference (Clin − Ref)"]
        for ai, (arr, label) in enumerate(zip([G_ref, G_clin, G_diff], labels)):
            axes[ai].bar(np.arange(len(arr)), arr,
                         color=gradient_cmap(component)(
                             (arr - arr.min()) / (arr.ptp() + 1e-12)
                         ),
                         edgecolor="none", width=1.0)
            axes[ai].set_title(label, fontsize=8.5)
            axes[ai].set_xlabel("Parcel")
            _despine(axes[ai])
        fig.suptitle(title or "Gradient group comparison", fontsize=10,
                     fontweight="semibold")
        fig.tight_layout()
        return fig, axes

    from nilearn import datasets, plotting

    fsavg  = datasets.fetch_surf_fsaverage(fsaverage)
    vlim   = max(np.abs(G_ref).max(), np.abs(G_clin).max())
    diff_lim = np.abs(G_diff).max()

    fig, axes = plt.subplots(1, 3, figsize=figsize,
                             subplot_kw={"projection": "3d"})

    for ai, (arr, label, cmap_i, vn, vx) in enumerate(zip(
        [G_ref, G_clin, G_diff],
        [f"Reference — G{component+1}",
         f"Clinical — G{component+1}",
         "Difference (Clin − Ref)"],
        [gradient_cmap(component)] * 2 + [_ZMAP_CMAP],
        [-vlim, -vlim, -diff_lim],
        [ vlim,  vlim,  diff_lim],
    )):
        plotting.plot_surf_stat_map(
            fsavg["infl_left"], arr,
            hemi="left", view="lateral",
            cmap=cmap_i, vmin=vn, vmax=vx,
            colorbar=True, bg_map=fsavg["sulc_left"],
            axes=axes[ai], title=label, alpha=0.92,
        )

    if title:
        fig.suptitle(title, fontsize=11, fontweight="semibold", y=1.02)
    fig.tight_layout()
    return fig, axes


def plot_spin_test_result(
    observed_r: float,
    null_distribution: np.ndarray,
    p_spin: float,
    brain_map_label: str = "gradient",
    gradient_label: str = "G1",
    figsize: Tuple[float, float] = (4.5, 3.5),
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Visualise a spin-test null distribution with the observed statistic.

    Shows the null distribution as a histogram / KDE with the observed
    Spearman r marked as a dashed vertical line.  The p-value is annotated.

    Parameters
    ----------
    observed_r : float
        The observed spatial correlation (Spearman r or Pearson r).
    null_distribution : array-like
        The null distribution of correlations from spin permutations.
    p_spin : float
        Spin-test p-value.
    """
    null = np.asarray(null_distribution, dtype=float)
    fig, ax = (plt.subplots(figsize=figsize) if ax is None else (plt.gcf(), ax))

    # Histogram
    ax.hist(null, bins=50, density=True, color="#bbbbbb",
            edgecolor="white", lw=0.4, alpha=0.8, label="Spin null")
    try:
        kde  = gaussian_kde(null, bw_method=0.35)
        xs   = np.linspace(null.min(), null.max(), 300)
        ax.plot(xs, kde(xs), color="#555555", lw=1.4)
    except Exception:
        pass

    ax.axvline(observed_r, color="#d64c2b", lw=2.0, ls="-",
               label=f"Observed r = {observed_r:.3f}")
    ax.axvline(0, color="#aaaaaa", lw=0.8, ls="--")

    sig_label = "**" if p_spin < 0.01 else ("*" if p_spin < 0.05 else "n.s.")
    ax.text(
        0.97, 0.96,
        f"$r_{{spin}}$ = {observed_r:.3f}\n"
        f"$p_{{spin}}$ = {p_spin:.4g}  {sig_label}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.6),
    )

    ax.set_xlabel("Spatial correlation (r)", labelpad=4)
    ax.set_ylabel("Density", labelpad=4)
    ax.set_title(
        title or f"Spin test: {brain_map_label} ~ {gradient_label}",
        pad=6
    )
    ax.legend(fontsize=7, loc="upper left")
    _despine(ax)
    fig.tight_layout()
    return fig, ax


def plot_normative_prevalence_bar(
    normative_result,
    parcellation=None,
    direction: str = "both",
    figsize: Tuple[float, float] = (6.5, 3.2),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Stacked bar chart of extreme deviation prevalence per Yeo network.

    Each bar shows the proportion of subjects × parcels within a network
    that exhibit positive (above normative) and negative (below normative)
    extreme deviations.  This figure type is common in normative modelling
    papers (e.g., Marquand et al., 2019).

    Parameters
    ----------
    direction : {'both', 'positive', 'negative'}
    """
    Z   = normative_result.z_scores
    thr = normative_result.z_threshold
    pos = normative_result.positive_deviations
    neg = normative_result.negative_deviations

    net_ids = np.asarray(parcellation.network_assignments)
    unique  = sorted(np.unique(net_ids).tolist())
    n_nets  = len(unique)

    pos_prev = np.array([pos[:, net_ids == n].mean() for n in unique]) * 100
    neg_prev = np.array([neg[:, net_ids == n].mean() for n in unique]) * 100

    fig, ax = plt.subplots(figsize=figsize)
    x    = np.arange(n_nets)
    cols = [YEO7_COLORS.get(n, "#999") for n in unique]

    if direction in ("both", "positive"):
        ax.bar(x, pos_prev, color=CLINICAL_PALETTE["ICU"], alpha=0.80,
               edgecolor="white", lw=0.5, label="Above norm. (+)")
    if direction in ("both", "negative"):
        ax.bar(x, -neg_prev, color=CLINICAL_PALETTE["Control"], alpha=0.80,
               edgecolor="white", lw=0.5, label="Below norm. (−)")

    ax.axhline(0, color="#444444", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([YEO7_NAMES.get(n, f"N{n}") for n in unique],
                       rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Prevalence (%)", labelpad=4)
    ax.set_title(title or "Extreme deviation prevalence by network", pad=6)
    ax.legend(fontsize=7, loc="best")
    _despine(ax)
    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# ██  PRIVATE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def _despine(
    ax: plt.Axes,
    top: bool = True,
    right: bool = True,
    left: bool = False,
    bottom: bool = False,
) -> None:
    """Remove specified spines from an axes (mimic seaborn.despine)."""
    for spine, remove in [("top", top), ("right", right),
                           ("left", left), ("bottom", bottom)]:
        ax.spines[spine].set_visible(not remove)


def _add_origin_lines(ax: plt.Axes, lw: float = 0.5, color: str = "#aaaaaa") -> None:
    """Add thin dashed lines at x=0 and y=0."""
    ax.axhline(0, color=color, lw=lw, ls="--", zorder=0)
    ax.axvline(0, color=color, lw=lw, ls="--", zorder=0)


def _error_bar(values: np.ndarray, error_type: str = "sem") -> float:
    """Compute an error bar value from an array."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0.0
    if error_type == "sem":
        return float(v.std() / np.sqrt(len(v)))
    elif error_type == "std":
        return float(v.std())
    elif error_type == "ci95":
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float((hi - lo) / 2)
    return 0.0


def _draw_gradient_fallback_panel(
    ax: plt.Axes,
    gradient_result,
    component: int,
) -> None:
    """Draw a simple parcel-index bar chart as fallback when nilearn is absent."""
    scores = gradient_result.gradients[:, component]
    norm   = (scores - scores.min()) / (scores.ptp() + 1e-12)
    cmap   = gradient_cmap(component)
    colors = cmap(norm)
    ax.bar(np.arange(len(scores)), scores,
           color=colors, edgecolor="none", width=1.0, rasterized=True)
    ax.axhline(0, color="#555555", lw=0.6)
    ax.set_xlabel("Parcel index", fontsize=7)
    ax.set_ylabel(f"G{component+1} score", fontsize=7)
    sm = ScalarMappable(cmap=cmap,
                        norm=Normalize(scores.min(), scores.max()))
    sm.set_array([])
    _add_colorbar(ax, sm, label=f"G{component+1}", shrink=0.7)
    _despine(ax)


# Convenience re-export so users can do bbg.viz.plot_shap_beeswarm(...)
# without needing to know about the `use_shap_lib` kwarg.
def _plot_shap_beeswarm_convenience(ml_result, **kwargs):
    """Alias with use_shap_lib=True by default."""
    return plot_shap_beeswarm(ml_result, use_shap_lib=True, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PUBLIC API SURFACE
# ─────────────────────────────────────────────────────────────────────────────

__all__ = [
    # Style
    "set_publication_style",
    "publication_context",
    "BBG_RCPARAMS",
    # Colours
    "YEO7_COLORS",
    "YEO7_NAMES",
    "YEO7_NAMES_LONG",
    "CLINICAL_PALETTE",
    "gradient_cmap",
    "yeo_colors",
    # Brain surface
    "plot_gradient_brain",
    "plot_zmap_brain",
    # Gradient space
    "plot_gradient_scatter",
    "plot_gradient_scatter_3d",
    "plot_scree",
    # Network
    "plot_network_polar_brain",
    "plot_network_bar",
    "plot_network_heatmap",
    # Connectivity / SC-FC
    "plot_connectivity_matrix",
    "plot_scfc_coupling",
    # Normative
    "plot_normative_deviation_heatmap",
    "plot_normative_violin",
    "plot_individual_deviation_profile",
    "plot_normative_prevalence_bar",
    # Bayesian
    "plot_bayesian_forest",
    "plot_bayesian_regression",
    "plot_bayesian_posterior_dist",
    "plot_bayesian_diagnostics",
    "plot_loo_comparison",
    # Graph theory
    "plot_hub_cartography_wheel",
    "plot_graph_connectome_wheel",
    "plot_participation_zscore_scatter",
    # ML / SHAP
    "plot_shap_beeswarm",
    "plot_umap_embedding",
    "plot_cv_performance",
    # Hippocampal
    "plot_hippocampal_flatmap",
    "plot_ap_axis_profile",
    # Spin test
    "plot_spin_test_result",
    "plot_gradient_group_comparison_maps",
    # Composite figures
    "figure_gradient_overview",
    "figure_clinical_comparison",
    "figure_ml_summary",
]
