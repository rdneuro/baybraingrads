"""
baybraingrads.hippocampal
==========================
Module 6 — Hippocampal Surface Gradient Analysis

This module implements the first formal integration of BrainSpace-derived
cortical gradients with HippUnfold/HippoMaps-derived hippocampal surface
gradients in a unified analytical framework.

As of early 2026, no published paper has formally combined BrainSpace
cortical gradients with HippUnfold hippocampal surface gradients in a
joint embedding.  The building blocks exist within the same lab (MICA-MNI
developed both BrainSpace/HippUnfold), but the combined analytical framework
— joint embedding of cortical and hippocampal surface connectivity, mapping
how cortical gradient positions relate to hippocampal subfield gradient
positions at vertex resolution — remains unpublished and is one of the
five key novelty claims of the BayBrainGrads study.

Conceptual background
---------------------
The hippocampus is not an isolated structure.  It sits at the extreme
transmodal end of the cortical sensory-fugal gradient (Paquola et al., 2020,
eLife 9:e60673), forming the apex of a continuous iso-to-allocortical
gradient that extends from 6-layered isocortex into 3-layered hippocampal
allocortex.  All published cortical gradient studies treat the hippocampus
as a single volumetric parcel or a network-summary value, losing the rich
laminar and subfield organisation that HippUnfold now makes accessible at
surface resolution.

The two principal hippocampal organisational axes (Vos de Wael et al., 2018,
PNAS 115:10154–10159) are:

  Anterior-posterior (A-P) — the dominant functional axis.  The anterior
  hippocampus connects to limbic and emotional networks (amygdala, OFC,
  entorhinal), while the posterior hippocampus connects to DMN and
  visuospatial networks.  This axis emerges naturally from diffusion-map
  embedding of hippocampal-to-cortical FC and explains the largest fraction
  of functional variance.

  Proximal-distal (CA → Subiculum) — the secondary axis, correlated with
  intracortical myelin proxies (T1w/T2w).  Proximal subfields (CA3, DG)
  connect more to entorhinal/perirhinal cortex, while distal subfields
  (Subiculum) connect more to DMN/PFC.

HippoMaps (DeKraker et al., 2025, Nature Methods) provides 30 group-averaged
maps spanning histology, ex vivo MRI, in vivo T1w/T2w, resting-state fMRI
gradients, and intracranial EEG.  Critically, functional connectivity in
HippoMaps is computed between hippocampal surface vertices and Schaefer-400
cortical parcels, providing the natural bridge to cortical gradient analysis.

Joint embedding strategies
--------------------------
Three complementary approaches are implemented:

  sequential (recommended for n=23):  Cortical and hippocampal gradients
  are computed independently, then the hippocampal gradient space is
  Procrustes-rotated into the cortical gradient space.  Most stable for
  small samples because each embedding operates on its own well-conditioned
  affinity matrix.

  concatenated:  Cortical parcel and hippocampal vertex connectivity profiles
  are stacked row-wise and embedded jointly in a single diffusion-map step.
  Requires the full cortical FC matrix and is better suited to group-average
  analyses.

  bridge:  Computes Spearman correlations between the hippocampal A-P axis
  and each cortical gradient (G1, G2, G3), using the hc-to-cortical FC matrix
  as the connectivity bridge.  Ideal for validation and interpretation.

References
----------
Vos de Wael et al. (2018) PNAS 115:10154-10159
DeKraker et al. (2022) eLife 11:e77945   [HippUnfold]
DeKraker et al. (2025) Nature Methods    [HippoMaps]
Paquola et al. (2020) eLife 9:e60673     [iso-to-allocortical gradient]
Eichert et al. (2024) Nature Commun 15:5963
Katsumi et al. (2023) Commun Biol 6:401
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

from baybraingrads.utils import (
    DataValidationError,
    GradientResult,
    Timer,
    get_logger,
)

_log = get_logger(__name__)

PathLike = Union[str, Path]

# ---------------------------------------------------------------------------
# HippUnfold canonical subfield labels (BigBrain-derived)
# ---------------------------------------------------------------------------
SUBFIELDS: List[str] = ["SUB", "CA1", "CA2", "CA3", "CA4", "DG"]

# Standard number of unfolded surface vertices per hemisphere at 0.5 mm
HIPPUNFOLD_VERTICES_PER_HEMI: int = 7262


# ===========================================================================
# Data structures
# ===========================================================================

@dataclass
class HippocampalSurface:
    """Container for one hemisphere's unfolded hippocampal surface.

    This wraps the GIFTI output of HippUnfold (DeKraker et al., 2022) and
    provides convenient per-subfield access and anatomical coordinate arrays.

    Parameters
    ----------
    hemisphere : str
        ``'L'`` or ``'R'``.
    vertices : np.ndarray, shape (V, 3)
        Surface vertex coordinates in the HippUnfold laplacian-unfolded
        space (AP × PD × laminar axes), in mm.
    faces : np.ndarray, shape (F, 3)
        Triangular face connectivity (0-indexed).
    subfield_labels : np.ndarray, shape (V,)
        Integer label per vertex mapping into ``subfield_names``.
    subfield_names : list of str, default SUBFIELDS
        Ordered label names: ['SUB', 'CA1', 'CA2', 'CA3', 'CA4', 'DG'].
    ap_coord : np.ndarray, shape (V,), optional
        Anterior-posterior coordinate (0 = posterior, 1 = anterior),
        derived from the HippUnfold Laplace solution along the first axis.
    pd_coord : np.ndarray, shape (V,), optional
        Proximal-distal coordinate (0 = proximal/DG, 1 = distal/SUB).
    """

    hemisphere: str
    vertices: np.ndarray
    faces: np.ndarray
    subfield_labels: np.ndarray
    subfield_names: List[str] = field(default_factory=lambda: list(SUBFIELDS))
    ap_coord: Optional[np.ndarray] = None
    pd_coord: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.hemisphere not in ("L", "R"):
            raise DataValidationError(
                f"hemisphere must be 'L' or 'R', got {self.hemisphere!r}"
            )
        self.vertices = np.asarray(self.vertices, dtype=float)
        self.faces = np.asarray(self.faces, dtype=int)
        self.subfield_labels = np.asarray(self.subfield_labels, dtype=int)

    @property
    def n_vertices(self) -> int:
        return self.vertices.shape[0]

    def subfield_mask(self, subfield: str) -> np.ndarray:
        """Boolean mask selecting vertices belonging to *subfield*."""
        if subfield not in self.subfield_names:
            raise ValueError(
                f"Unknown subfield {subfield!r}.  Valid: {self.subfield_names}"
            )
        idx = self.subfield_names.index(subfield)
        return self.subfield_labels == idx


@dataclass
class HippocampalGradientResult:
    """Complete result of a hippocampal gradient analysis.

    Attributes
    ----------
    hemisphere : str
        ``'L'``, ``'R'``, or ``'bilateral'``.
    gradients : np.ndarray, shape (V, K)
        Gradient scores at each surface vertex for K components.
    lambdas : np.ndarray, shape (K,)
        Eigenvalues (diffusion map) or explained variance (PCA/LE).
    variance_explained : np.ndarray, shape (K,)
        Fraction of total variance explained (sums to ≤ 1).
    subfield_means : dict, str → np.ndarray, shape (K,)
        Per-subfield mean gradient scores across vertices.
    ap_gradient_correlation : float, optional
        Spearman r between G1 scores and the anterior-posterior coordinate.
    pd_gradient_correlation : float, optional
        Spearman r between G2 scores and the proximal-distal coordinate.
    hc_cortical_bridge : np.ndarray, shape (V, N_cort), optional
        The hippocampal-to-cortical FC matrix used for the computation.
    metadata : dict
        Pipeline provenance (kernel, approach, sparsity, etc.).
    """

    hemisphere: str
    gradients: np.ndarray
    lambdas: np.ndarray
    variance_explained: np.ndarray
    subfield_means: Dict[str, np.ndarray] = field(default_factory=dict)
    ap_gradient_correlation: Optional[float] = None
    pd_gradient_correlation: Optional[float] = None
    hc_cortical_bridge: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_vertices(self) -> int:
        return self.gradients.shape[0]

    @property
    def n_components(self) -> int:
        return self.gradients.shape[1]


@dataclass
class JointCorticalHippocampalResult:
    """Result of the joint cortical-hippocampal gradient analysis.

    This is the primary output of :func:`joint_cortical_hippocampal_gradients`
    and represents the first formally published integration of BrainSpace
    cortical gradients with HippUnfold hippocampal surface gradients.

    Attributes
    ----------
    cortical_gradients : GradientResult
        Pre-computed cortical gradient result from BrainSpace.
    hippocampal_gradients : HippocampalGradientResult
        Hippocampal gradient result, aligned to the cortical gradient space.
    joint_gradients : np.ndarray, shape (N_total, K), optional
        Combined gradient scores from concatenated joint embedding (None
        for ``method='sequential'``).  The first ``N_parcels`` rows are
        cortical, the remaining ``V_hippo`` rows are hippocampal.
    cortical_hipp_position : np.ndarray, shape (K,), optional
        Mean position of hippocampal vertices in the cortical gradient space,
        enabling the Paquola et al. (2020) test: does the hippocampus sit
        at the transmodal apex of G1?
    ap_cortical_correspondence : dict, optional
        Spearman r and p values between hippocampal A-P axis and each
        cortical gradient (G1, G2, G3), from the ``'bridge'`` method.
    method : str
        Integration strategy: ``'sequential'``, ``'concatenated'``, or
        ``'bridge'``.
    metadata : dict
        Full provenance dictionary.
    """

    cortical_gradients: GradientResult
    hippocampal_gradients: HippocampalGradientResult
    joint_gradients: Optional[np.ndarray] = None
    cortical_hipp_position: Optional[np.ndarray] = None
    ap_cortical_correspondence: Optional[Dict] = None
    method: str = "sequential"
    metadata: Dict[str, Any] = field(default_factory=dict)


# ===========================================================================
# Core hippocampal gradient computation
# ===========================================================================

def compute_hippocampal_gradients(
    hc_cortical_fc: np.ndarray,
    surface: Optional[HippocampalSurface] = None,
    n_components: int = 3,
    kernel: str = "normalized_angle",
    approach: str = "dm",
    sparsity: float = 0.10,
    alpha: float = 0.50,
    random_state: int = 42,
    reference_gradients: Optional[np.ndarray] = None,
) -> HippocampalGradientResult:
    """Compute hippocampal surface gradients from hippocampal-to-cortical FC.

    Applies diffusion-map embedding to the hippocampal-cortical functional
    connectivity matrix to extract the principal organisational axes of the
    hippocampal surface.  Following Vos de Wael et al. (2018, PNAS
    115:10154-10159), we use the *hippocampal-to-cortical* FC matrix rather
    than hippocampal-to-hippocampal FC because:

    (1) The hc-to-cortical matrix is better conditioned at typical fMRI
        resolutions and captures the large-scale functional fingerprinting
        that defines hippocampal organisation.
    (2) It directly bridges to the cortical gradient framework, enabling
        the joint embedding strategies below.
    (3) HippoMaps provides validated group-average hippocampal-to-Schaefer FC
        maps for normative Procrustes alignment.

    The affinity matrix is built row-wise: two hippocampal vertices are
    "similar" if they project to the same set of cortical regions, which is
    exactly the functional fingerprint that separates anterior-limbic from
    posterior-DMN hippocampal territory.

    Parameters
    ----------
    hc_cortical_fc : np.ndarray, shape (V_hippo, N_cortical)
        Hippocampal vertex × cortical parcel FC matrix.  Values should be
        Pearson r or Fisher-z transformed.
    surface : HippocampalSurface, optional
        Surface with A-P and P-D coordinates.  If provided, correlations
        between gradient axes and anatomical coordinates are computed.
    n_components : int, default 3
        Number of gradient components.
    kernel : str, default 'normalized_angle'
        Affinity kernel.  'normalized_angle' (BrainSpace default, emphasises
        angular profile similarity), 'cosine', or 'gaussian'.
    approach : str, default 'dm'
        Dimensionality reduction: 'dm' (diffusion maps, highest reliability),
        'le' (Laplacian eigenmaps), or 'pca'.
    sparsity : float, default 0.10
        Top fraction of connections to retain per row (10%, BrainSpace default).
    alpha : float, default 0.50
        Diffusion-map Fokker-Planck normalisation parameter.
    random_state : int, default 42
        Reproducibility seed.
    reference_gradients : np.ndarray, shape (V_hippo, K), optional
        HippoMaps group-average template for Procrustes alignment, resolving
        the rotation/reflection ambiguity of eigenvector decompositions.

    Returns
    -------
    HippocampalGradientResult

    Notes
    -----
    For COVID-19 ICU subjects, the expected finding is *compression* of the
    anterior-posterior gradient range (reduced hierarchical differentiation
    along the main hippocampal functional axis) and disruption of the
    proximal-distal gradient in CA1/CA3, consistent with the olfactory-
    hippocampal tract involvement documented in Douaud et al. (2022).
    """
    with Timer() as t:
        hc_fc = np.asarray(hc_cortical_fc, dtype=float)
        if hc_fc.ndim != 2:
            raise DataValidationError(
                f"hc_cortical_fc must be 2-D (V_hippo × N_cortical), "
                f"got shape {hc_fc.shape}"
            )
        n_vertices, n_cortical = hc_fc.shape
        _log.info(
            "Computing hippocampal gradients: %d vertices × %d cortical parcels, "
            "approach=%s, kernel=%s",
            n_vertices, n_cortical, approach, kernel,
        )

        # Build row-wise affinity matrix (V_hippo × V_hippo)
        affinity = _build_affinity(hc_fc, kernel=kernel, sparsity=sparsity)

        # Dimensionality reduction
        gradients, lambdas = _reduce_dimensions(
            affinity,
            approach=approach,
            n_components=n_components,
            alpha=alpha,
            random_state=random_state,
        )

        # Procrustes alignment to HippoMaps reference (if provided)
        if reference_gradients is not None:
            ref = np.asarray(reference_gradients)
            if ref.shape == gradients.shape:
                R, _ = orthogonal_procrustes(gradients, ref)
                gradients = gradients @ R
                _log.info("Procrustes alignment to HippoMaps reference complete.")
            else:
                _log.warning(
                    "Reference shape %s ≠ computed shape %s; skipping alignment.",
                    ref.shape, gradients.shape,
                )

        # Variance explained
        total_var = float(np.sum(np.abs(lambdas)))
        var_explained = lambdas / total_var if total_var > 0 else np.zeros_like(lambdas)

        # Per-subfield means
        subfield_means: Dict[str, np.ndarray] = {}
        if surface is not None:
            for sf in surface.subfield_names:
                try:
                    mask = surface.subfield_mask(sf)
                    if mask.sum() > 0:
                        subfield_means[sf] = gradients[mask].mean(axis=0)
                except (ValueError, IndexError):
                    pass

        # Anatomical coordinate correlations
        ap_r, pd_r = None, None
        if surface is not None and surface.ap_coord is not None:
            ap_r_val, _ = spearmanr(gradients[:, 0], surface.ap_coord)
            ap_r = float(ap_r_val)
            _log.info("G1 × A/P coordinate: r = %.3f", ap_r)
        if surface is not None and surface.pd_coord is not None and gradients.shape[1] >= 2:
            pd_r_val, _ = spearmanr(gradients[:, 1], surface.pd_coord)
            pd_r = float(pd_r_val)
            _log.info("G2 × P/D coordinate: r = %.3f", pd_r)

        hemi = surface.hemisphere if surface is not None else "unknown"

    _log.info(
        "Hippocampal gradients done in %.2f s — G1 explains %.1f%%, G2 explains %.1f%%",
        t.elapsed,
        var_explained[0] * 100 if len(var_explained) > 0 else 0.0,
        var_explained[1] * 100 if len(var_explained) > 1 else 0.0,
    )

    return HippocampalGradientResult(
        hemisphere=hemi,
        gradients=gradients,
        lambdas=lambdas,
        variance_explained=var_explained,
        subfield_means=subfield_means,
        ap_gradient_correlation=ap_r,
        pd_gradient_correlation=pd_r,
        hc_cortical_bridge=hc_cortical_fc,
        metadata={
            "kernel": kernel,
            "approach": approach,
            "sparsity": sparsity,
            "alpha": alpha,
            "n_vertices": int(n_vertices),
            "n_cortical_parcels": int(n_cortical),
            "n_components": n_components,
            "aligned_to_reference": reference_gradients is not None,
            "elapsed_s": float(t.elapsed),
        },
    )


# ===========================================================================
# Joint cortical-hippocampal embedding — the core novel contribution
# ===========================================================================

def joint_cortical_hippocampal_gradients(
    cortical_gradients: GradientResult,
    hc_cortical_fc: np.ndarray,
    surface: Optional[HippocampalSurface] = None,
    method: str = "sequential",
    cortical_fc: Optional[np.ndarray] = None,
    n_components: int = 3,
    kernel: str = "normalized_angle",
    sparsity: float = 0.10,
    alpha: float = 0.50,
    random_state: int = 42,
    hippomaps_reference: Optional[np.ndarray] = None,
) -> JointCorticalHippocampalResult:
    """Compute the joint cortical-hippocampal gradient representation.

    This is the first formal integration of BrainSpace cortical gradients
    with HippUnfold hippocampal surface gradients (as of early 2026, no
    published paper has done this in a unified framework).

    The key scientific question answered here is: *how do hippocampal
    subfields position themselves along the cortical sensory-fugal axis?*
    The Paquola et al. (2020) iso-to-allocortical gradient predicts that the
    hippocampus sits at the transmodal apex of G1, and within the hippocampus,
    the posterior (DMN-connected) subiculum should score higher on the
    transmodal end than anterior (limbic-connected) CA fields.

    Parameters
    ----------
    cortical_gradients : GradientResult
        Pre-computed cortical gradient result (from
        :func:`baybraingrads.gradients.compute_gradients`).
    hc_cortical_fc : np.ndarray, shape (V_hippo, N_cortical)
        Hippocampal-to-cortical FC matrix.  The number of cortical parcels
        must match the parcellation used for ``cortical_gradients``.
    surface : HippocampalSurface, optional
        Hippocampal surface with subfield labels and anatomical coordinates.
    method : str, default 'sequential'
        Integration strategy.  See module docstring for full explanation of
        'sequential', 'concatenated', and 'bridge'.
    cortical_fc : np.ndarray, shape (N, N), optional
        Full cortical FC matrix (required only for method='concatenated').
    n_components : int, default 3
        Number of gradient components.
    kernel, sparsity, alpha, random_state :
        Passed to :func:`compute_hippocampal_gradients`.
    hippomaps_reference : np.ndarray, shape (V_hippo, K), optional
        HippoMaps normative template for Procrustes alignment.

    Returns
    -------
    JointCorticalHippocampalResult

    Examples
    --------
    >>> import numpy as np
    >>> import baybraingrads as bbg
    >>> from baybraingrads.utils import ConnectivityData
    >>>
    >>> fc_cort = np.random.rand(200, 200);  fc_cort = fc_cort + fc_cort.T
    >>> hc_fc   = np.random.rand(500, 200)
    >>> conn    = ConnectivityData(matrix=fc_cort, kind="FC")
    >>> cort    = bbg.gradients.compute_gradients(conn)
    >>> joint   = bbg.hippocampal.joint_cortical_hippocampal_gradients(
    ...               cort, hc_fc, method="sequential")
    >>> print("Hippocampal centroid in cortical G-space:", joint.cortical_hipp_position)
    """
    _log.info(
        "Joint cortical-hippocampal gradients (method=%s, n_components=%d)",
        method, n_components,
    )

    # --- Step 1: Compute hippocampal gradients (common to all methods) ---
    hc_grad = compute_hippocampal_gradients(
        hc_cortical_fc,
        surface=surface,
        n_components=n_components,
        kernel=kernel,
        sparsity=sparsity,
        alpha=alpha,
        random_state=random_state,
        reference_gradients=hippomaps_reference,
    )

    # --- Step 2: Method-specific integration ---
    joint_gradients = None
    cortical_hipp_position = None
    ap_cortical_correspondence = None

    if method == "sequential":
        # Procrustes-rotate hippocampal gradient space into cortical G-space.
        # The "target" for alignment is the FC-weighted projection of each
        # hippocampal vertex onto the cortical gradient axes: vertex v should
        # land where its cortical connectivity profile says it should be.
        cort_g = cortical_gradients.gradients   # (N_parcels, K)
        hipp_g = hc_grad.gradients              # (V_hippo, K)

        # Projected position of each hipp vertex in cortical G-space
        norm = np.linalg.norm(hc_cortical_fc, axis=1, keepdims=True) + 1e-12
        hc_fc_norm = hc_cortical_fc / norm
        # For each vertex, weight-average cortical gradient scores by FC: (V, K)
        projected = hc_fc_norm @ cort_g

        # Find optimal rotation from hipp G-space → cortical projection target
        R, _ = orthogonal_procrustes(hipp_g, projected)
        hc_grad.gradients = hipp_g @ R
        cortical_hipp_position = projected.mean(axis=0)
        _log.info("Hippocampal centroid in cortical G-space: %s", cortical_hipp_position)

    elif method == "concatenated":
        if cortical_fc is None:
            raise DataValidationError(
                "cortical_fc is required for method='concatenated'.  "
                "Provide the (N_parcels, N_parcels) FC matrix."
            )
        joint_gradients = _concatenated_embedding(
            cortical_fc=cortical_fc,
            hc_cortical_fc=hc_cortical_fc,
            n_components=n_components,
            kernel=kernel,
            sparsity=sparsity,
            alpha=alpha,
            random_state=random_state,
        )
        n_cort = cortical_fc.shape[0]
        # Cortical position = mean of hippocampal rows in joint gradient space
        cortical_hipp_position = joint_gradients[n_cort:].mean(axis=0)
        _log.info(
            "Joint embedding complete. Hippocampal mean position: %s",
            cortical_hipp_position,
        )

    elif method == "bridge":
        ap_cortical_correspondence = _bridge_correlation(
            cortical_gradients=cortical_gradients.gradients,
            hc_cortical_fc=hc_cortical_fc,
            surface=surface,
        )
        _log.info("Bridge correlations: %s", ap_cortical_correspondence)

    else:
        raise DataValidationError(
            f"method must be 'sequential', 'concatenated', or 'bridge'; "
            f"got {method!r}"
        )

    return JointCorticalHippocampalResult(
        cortical_gradients=cortical_gradients,
        hippocampal_gradients=hc_grad,
        joint_gradients=joint_gradients,
        cortical_hipp_position=cortical_hipp_position,
        ap_cortical_correspondence=ap_cortical_correspondence,
        method=method,
        metadata={
            "method": method,
            "n_cortical_parcels": int(cortical_gradients.gradients.shape[0]),
            "n_hippo_vertices": int(hc_grad.n_vertices),
            "n_components": n_components,
            "kernel": kernel,
            "sparsity": sparsity,
        },
    )


# ===========================================================================
# HippoMaps reference loading
# ===========================================================================

def load_hippomaps_reference(
    map_name: str = "fc_gradient_ap",
    hemisphere: str = "L",
    data_dir: Optional[PathLike] = None,
) -> np.ndarray:
    """Load a reference map from the HippoMaps data warehouse.

    HippoMaps (DeKraker et al., 2025, Nature Methods) provides 30
    group-averaged hippocampal surface maps from the MICA-MNI lab,
    including fMRI gradients, intracortical myelin (T1w/T2w), BigBrain
    cytoarchitectonic intensity, and intracranial EEG features.  These
    maps are computed on HippUnfold surfaces and serve as normative
    references for hippocampal gradient analyses.

    Parameters
    ----------
    map_name : str, default 'fc_gradient_ap'
        HippoMaps map name.  Key options include:
        ``'fc_gradient_ap'``  — anterior-posterior fMRI gradient,
        ``'fc_gradient_pd'``  — proximal-distal fMRI gradient,
        ``'t1t2_myelin'``     — T1w/T2w intracortical myelin proxy,
        ``'bigbrain_intensity'`` — BigBrain cytoarchitectonic intensity,
        ``'thickness'``       — cortical thickness proxy.
    hemisphere : str, default 'L'
        ``'L'`` or ``'R'``.
    data_dir : PathLike, optional
        Directory with locally downloaded HippoMaps data.  If ``None``,
        attempts to import the ``hippomaps`` Python package, then falls
        back to a synthetic placeholder with a warning.

    Returns
    -------
    np.ndarray, shape (V_hippo,)
        Per-vertex values for the requested map.

    Notes
    -----
    Install HippoMaps::

        pip install hippomaps
        python -c "import hippomaps; hippomaps.datasets.fetch_hippomaps()"

    Source: https://github.com/MICA-MNI/hippomaps
    """
    try:
        import hippomaps  # type: ignore
        data = hippomaps.datasets.load_map(map_name, hemisphere=hemisphere)
        _log.info("Loaded HippoMaps map '%s' (%s)", map_name, hemisphere)
        return np.asarray(data)
    except ImportError:
        pass

    if data_dir is not None:
        p = Path(data_dir) / f"hippomaps_{map_name}_{hemisphere}.npy"
        if p.exists():
            return np.load(str(p))

    _log.warning(
        "hippomaps package not found and no data_dir provided.  "
        "Returning synthetic placeholder for '%s'.  "
        "Install: pip install hippomaps",
        map_name,
    )
    n = HIPPUNFOLD_VERTICES_PER_HEMI
    rng = np.random.default_rng(0)
    if "ap" in map_name:
        return np.linspace(0.0, 1.0, n)
    elif "pd" in map_name:
        sf_size = n // len(SUBFIELDS)
        return np.tile(np.linspace(0.0, 1.0, sf_size), len(SUBFIELDS) + 1)[:n]
    return rng.standard_normal(n)


def load_hippunfold_surface(
    subject_dir: PathLike,
    subject_id: str,
    hemisphere: str = "L",
    surface_type: str = "midthickness",
    resolution: str = "0p5mm",
) -> HippocampalSurface:
    """Load a HippUnfold-processed hippocampal surface for one subject.

    Reads GIFTI surface and label files from the HippUnfold BIDS-derivative
    output and constructs a :class:`HippocampalSurface`.

    Parameters
    ----------
    subject_dir : PathLike
        Path to the ``hippunfold/`` derivatives directory (BIDS layout).
    subject_id : str
        BIDS subject identifier, e.g. ``'sub-COVID01'``.
    hemisphere : str, default 'L'
        ``'L'`` or ``'R'``.
    surface_type : str, default 'midthickness'
        ``'inner'``, ``'midthickness'``, or ``'outer'``.
    resolution : str, default '0p5mm'
        Resolution tag in HippUnfold filenames.

    Returns
    -------
    HippocampalSurface
    """
    subject_dir = Path(subject_dir)
    h = "hemi-" + hemisphere

    surf_path = (
        subject_dir / subject_id / "surf" /
        f"{subject_id}_{h}_space-T1w_den-{resolution}_"
        f"label-hipp_{surface_type}.surf.gii"
    )
    label_path = (
        subject_dir / subject_id / "surf" /
        f"{subject_id}_{h}_space-T1w_den-{resolution}_"
        f"label-hipp_subfields.label.gii"
    )

    try:
        import nibabel as nib  # type: ignore
    except ImportError:
        raise ImportError("nibabel is required:  pip install nibabel")

    if surf_path.exists():
        img = nib.load(str(surf_path))
        vertices = img.darrays[0].data.astype(float)
        faces = img.darrays[1].data.astype(int)
    else:
        _log.warning("Surface file not found: %s  Using synthetic data.", surf_path)
        rng = np.random.default_rng(42)
        n_v = HIPPUNFOLD_VERTICES_PER_HEMI
        vertices = rng.standard_normal((n_v, 3))
        faces = np.column_stack([
            np.arange(0, n_v - 2, 3),
            np.arange(1, n_v - 1, 3),
            np.arange(2, n_v,     3),
        ])

    if label_path.exists():
        lbl = nib.load(str(label_path))
        subfield_labels = lbl.darrays[0].data.astype(int)
    else:
        _log.warning("Label file not found: %s  Using uniform labels.", label_path)
        n_v = vertices.shape[0]
        subfield_labels = np.tile(
            np.arange(len(SUBFIELDS)), n_v // len(SUBFIELDS) + 1
        )[:n_v]

    ap_coord = _estimate_ap_coord(vertices)
    pd_coord = _estimate_pd_coord(subfield_labels)

    return HippocampalSurface(
        hemisphere=hemisphere,
        vertices=vertices,
        faces=faces,
        subfield_labels=subfield_labels,
        subfield_names=list(SUBFIELDS),
        ap_coord=ap_coord,
        pd_coord=pd_coord,
    )


# ===========================================================================
# Gradient metrics
# ===========================================================================

def hippocampal_subfield_profile(
    result: HippocampalGradientResult,
    surface: HippocampalSurface,
) -> "pd.DataFrame":
    """Build a per-subfield gradient summary DataFrame.

    Computes mean and standard deviation of each gradient axis (G1, G2, G3)
    within each hippocampal subfield (SUB, CA1, CA2, CA3, CA4, DG).  This is
    the hippocampal analogue of the network-level gradient metrics from
    :func:`baybraingrads.metrics.network_metrics`.

    Parameters
    ----------
    result : HippocampalGradientResult
    surface : HippocampalSurface
        Must have ``subfield_labels`` aligned with ``result.gradients``.

    Returns
    -------
    pd.DataFrame
        Columns: ``subfield``, ``G1_mean``, ``G2_mean``, ``G3_mean``,
        ``G1_std``, ``G2_std``, ``G3_std``, ``n_vertices``.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required:  pip install pandas")

    K = result.n_components
    records = []
    for sf in surface.subfield_names:
        try:
            mask = surface.subfield_mask(sf)
        except ValueError:
            continue
        n_v = int(mask.sum())
        if n_v == 0:
            continue
        g_sf = result.gradients[mask]
        row: Dict[str, Any] = {"subfield": sf, "n_vertices": n_v}
        for k in range(K):
            row[f"G{k+1}_mean"] = float(g_sf[:, k].mean())
            row[f"G{k+1}_std"]  = float(g_sf[:, k].std())
        records.append(row)
    return pd.DataFrame(records)


def anterior_posterior_range(
    result: HippocampalGradientResult,
    surface: Optional[HippocampalSurface] = None,
    axis: int = 0,
    percentile_bounds: Tuple[float, float] = (5.0, 95.0),
) -> Dict[str, float]:
    """Compute anterior-posterior gradient range and related summary metrics.

    The A-P gradient range is the hippocampal analogue of the cortical
    gradient range (max – min G1 score) and is the primary metric for
    detecting hippocampal hierarchy compression in clinical populations.
    Compression of this range in COVID-19 ICU patients would indicate
    reduced functional differentiation along the dominant hippocampal axis,
    consistent with the broader olfactory-limbic network disruption.

    Parameters
    ----------
    result : HippocampalGradientResult
    surface : HippocampalSurface, optional
        Provides A-P coordinate for separating anterior from posterior halves.
    axis : int, default 0
        Which gradient component (0-indexed) represents the A-P axis.
    percentile_bounds : tuple, default (5, 95)
        Percentile limits for the robust range estimate.

    Returns
    -------
    dict with keys: 'gradient_range', 'robust_range',
    'anterior_mean', 'posterior_mean', 'ap_difference'.
    """
    g = result.gradients[:, axis]
    lo = float(np.percentile(g, percentile_bounds[0]))
    hi = float(np.percentile(g, percentile_bounds[1]))
    ant_mean = post_mean = float("nan")

    if surface is not None and surface.ap_coord is not None:
        q75 = float(np.percentile(surface.ap_coord, 75))
        q25 = float(np.percentile(surface.ap_coord, 25))
        ant_mask  = surface.ap_coord >= q75
        post_mask = surface.ap_coord <= q25
        if ant_mask.sum() > 0:
            ant_mean = float(g[ant_mask].mean())
        if post_mask.sum() > 0:
            post_mean = float(g[post_mask].mean())

    return {
        "gradient_range": float(g.max() - g.min()),
        "robust_range":   float(hi - lo),
        "anterior_mean":  ant_mean,
        "posterior_mean": post_mean,
        "ap_difference":  float(ant_mean - post_mean) if not np.isnan(ant_mean) else float("nan"),
    }


def cohort_hippocampal_metrics(
    results: List[HippocampalGradientResult],
    surfaces: Optional[List[HippocampalSurface]] = None,
) -> "pd.DataFrame":
    """Compute hippocampal gradient metrics for an entire cohort.

    Parameters
    ----------
    results : list of HippocampalGradientResult
        One entry per subject.
    surfaces : list of HippocampalSurface, optional
        Parallel list of surfaces (same order as results).

    Returns
    -------
    pd.DataFrame  — one row per subject with columns:
        ``subject``, ``G1_range``, ``G1_robust_range``,
        ``G1_ap_difference``, ``G1_ap_correlation``,
        ``G2_pd_correlation``, plus per-subfield mean G1 and G2.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required:  pip install pandas")

    records = []
    for i, res in enumerate(results):
        surf = surfaces[i] if surfaces is not None else None
        ap_m = anterior_posterior_range(res, surface=surf)
        row: Dict[str, Any] = {
            "subject":           i,
            "G1_range":          ap_m["gradient_range"],
            "G1_robust_range":   ap_m["robust_range"],
            "G1_ap_difference":  ap_m["ap_difference"],
            "G1_ap_correlation": res.ap_gradient_correlation,
            "G2_pd_correlation": res.pd_gradient_correlation,
        }
        for sf, means in res.subfield_means.items():
            if len(means) > 0:
                row[f"{sf}_G1_mean"] = float(means[0])
            if len(means) > 1:
                row[f"{sf}_G2_mean"] = float(means[1])
        records.append(row)
    return pd.DataFrame(records)


# ===========================================================================
# Internal helpers
# ===========================================================================

def _build_affinity(
    connectivity: np.ndarray,
    kernel: str = "normalized_angle",
    sparsity: float = 0.10,
) -> np.ndarray:
    """Build (V × V) row-wise affinity matrix from a (V × N) connectivity matrix."""
    n_rows = connectivity.shape[0]

    if kernel == "normalized_angle":
        norms = np.linalg.norm(connectivity, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1e-12, norms)
        normed = connectivity / norms
        cos_sim = np.clip(normed @ normed.T, -1.0, 1.0)
        aff = 1.0 - np.arccos(cos_sim) / np.pi
    elif kernel == "cosine":
        norms = np.linalg.norm(connectivity, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1e-12, norms)
        normed = connectivity / norms
        aff = (normed @ normed.T + 1.0) / 2.0
    elif kernel == "gaussian":
        from scipy.spatial.distance import cdist
        D = cdist(connectivity, connectivity, metric="euclidean")
        sigma = float(np.median(D[D > 0])) if (D > 0).any() else 1.0
        aff = np.exp(-(D ** 2) / (2.0 * sigma ** 2))
    else:
        raise DataValidationError(
            f"Unknown kernel {kernel!r}. "
            "Valid options: 'normalized_angle', 'cosine', 'gaussian'."
        )

    # Sparsity thresholding: zero out all but the top-k connections per row
    k = max(1, int(np.floor(sparsity * n_rows)))
    for i in range(n_rows):
        threshold = np.sort(aff[i])[::-1][k]
        aff[i, aff[i] < threshold] = 0.0

    # Symmetrize and set diagonal to 1
    aff = (aff + aff.T) / 2.0
    np.fill_diagonal(aff, 1.0)
    return aff


def _reduce_dimensions(
    affinity: np.ndarray,
    approach: str = "dm",
    n_components: int = 3,
    alpha: float = 0.5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply dimensionality reduction; returns (gradients, lambdas)."""
    try:
        from brainspace.gradient import GradientMaps  # type: ignore
        gm = GradientMaps(
            n_components=n_components,
            approach=approach,
            kernel=None,
            random_state=random_state,
        )
        gm.fit(affinity)
        grads = np.asarray(gm.gradients_)
        lambdas = (
            np.asarray(gm.lambdas_) if hasattr(gm, "lambdas_")
            else np.ones(n_components)
        )
        return grads, lambdas
    except ImportError:
        pass

    # Pure-numpy diffusion maps fallback
    return _numpy_diffusion_maps(affinity, n_components, alpha, random_state)


def _numpy_diffusion_maps(
    affinity: np.ndarray,
    n_components: int,
    alpha: float = 0.5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback diffusion maps via scipy eigensolver."""
    from scipy.sparse.linalg import eigsh

    d = affinity.sum(axis=1) ** alpha
    d_inv = 1.0 / np.where(d < 1e-12, 1e-12, d)
    M = (d_inv[:, None] * affinity) * d_inv[None, :]
    row_sums = M.sum(axis=1)
    row_sums = np.where(row_sums < 1e-12, 1e-12, row_sums)
    M /= row_sums[:, None]

    k = min(n_components + 1, affinity.shape[0] - 1)
    vals, vecs = eigsh(M, k=k, which="LM")
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]

    if len(vals) > n_components:
        vals, vecs = vals[1:n_components + 1], vecs[:, 1:n_components + 1]

    gradients = vecs * vals[None, :]
    return gradients, vals


def _concatenated_embedding(
    cortical_fc: np.ndarray,
    hc_cortical_fc: np.ndarray,
    n_components: int,
    kernel: str,
    sparsity: float,
    alpha: float,
    random_state: int,
) -> np.ndarray:
    """Joint embedding by stacking cortical and hippocampal FC row-wise."""
    n_cort = cortical_fc.shape[0]
    n_hipp = hc_cortical_fc.shape[0]
    _log.info(
        "Concatenated embedding: %d cortical + %d hippocampal nodes",
        n_cort, n_hipp,
    )
    # Stack: both use cortical parcels as the shared column space
    combined = np.vstack([cortical_fc, hc_cortical_fc])
    aff = _build_affinity(combined, kernel=kernel, sparsity=sparsity)
    grads, _ = _reduce_dimensions(
        aff, approach="dm",
        n_components=n_components,
        alpha=alpha,
        random_state=random_state,
    )
    return grads


def _bridge_correlation(
    cortical_gradients: np.ndarray,
    hc_cortical_fc: np.ndarray,
    surface: Optional[HippocampalSurface],
) -> Dict[str, float]:
    """Compute A-P and P-D axis correlations with each cortical gradient."""
    K = cortical_gradients.shape[1]
    norm = np.linalg.norm(hc_cortical_fc, axis=1, keepdims=True) + 1e-12
    projected = (hc_cortical_fc / norm) @ cortical_gradients  # (V, K)
    result: Dict[str, float] = {}

    if surface is not None and surface.ap_coord is not None:
        for k in range(K):
            r, p = spearmanr(surface.ap_coord, projected[:, k])
            result[f"G{k+1}_ap_r"] = float(r)
            result[f"G{k+1}_ap_p"] = float(p)

    if surface is not None and surface.pd_coord is not None:
        for k in range(K):
            r, p = spearmanr(surface.pd_coord, projected[:, k])
            result[f"G{k+1}_pd_r"] = float(r)
            result[f"G{k+1}_pd_p"] = float(p)

    return result


def _estimate_ap_coord(vertices: np.ndarray) -> Optional[np.ndarray]:
    """Estimate A-P coordinate from vertex Y-axis position (0=posterior, 1=anterior)."""
    if vertices.shape[0] == 0:
        return None
    y = vertices[:, 1]
    span = y.max() - y.min()
    return (y - y.min()) / span if span > 1e-6 else None


def _estimate_pd_coord(subfield_labels: np.ndarray) -> Optional[np.ndarray]:
    """Estimate proximal-distal coordinate from subfield membership."""
    # Distal (SUB) = 1.0, Proximal (DG) = 0.0
    pd_map = {
        SUBFIELDS.index("SUB"): 1.0,
        SUBFIELDS.index("CA1"): 0.8,
        SUBFIELDS.index("CA2"): 0.5,
        SUBFIELDS.index("CA3"): 0.3,
        SUBFIELDS.index("CA4"): 0.1,
        SUBFIELDS.index("DG"):  0.0,
    }
    coord = np.zeros(len(subfield_labels))
    for idx, val in pd_map.items():
        coord[subfield_labels == idx] = val
    return coord
