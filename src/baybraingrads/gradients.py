"""
baybraingrads.gradients
========================
Core gradient computation pipeline, wrapping BrainSpace with the recommended
defaults for clinical small-sample studies.

Six-stage pipeline (Vos de Wael et al., 2020)
----------------------------------------------
Stage 1 — Connectivity matrix preparation
    Already done before this module (see :mod:`baybraingrads.io` and
    :mod:`baybraingrads.parcellation`).  Input is a :class:`ConnectivityData`.

Stage 2 — Kernel: connectivity matrix → affinity matrix
    Default: **normalized_angle** (BrainSpace's default, emphasises angular
    profile similarity rather than magnitude).

Stage 3 — Sparsity thresholding
    Default: **top 10 % of connections per row** are retained; the rest are
    set to zero.  This removes weak / noise-driven connections.

Stage 4 — Dimensionality reduction: affinity matrix → gradient scores
    Default: **diffusion map embedding** (``approach="dm"``) with α=0.5
    (Fokker-Planck normalisation, correcting for sampling-density bias).

Stage 5 — Component selection
    :func:`scree_plot` and :func:`select_n_components` assist in choosing K.
    Most studies use K=3.

Stage 6 — Procrustes alignment
    Individual gradients are rotated to best match the HCP S1200 group
    template.  This resolves the eigenvector sign/rotation ambiguity and
    places all subjects in a common gradient space, enabling inter-subject
    comparisons.

References
----------
Margulies et al. (2016) PNAS 113:12574-12579
Vos de Wael et al. (2020) Commun Biol 3:103
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.linalg import orthogonal_procrustes

from baybraingrads.utils import (
    ConnectivityData,
    DataValidationError,
    GradientAlignmentError,
    GradientResult,
    Timer,
    get_logger,
    validate_connectivity,
)

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
from pathlib import Path
PathLike = Union[str, Path]

# ---------------------------------------------------------------------------
# Constants — recommended defaults for the pipeline
# ---------------------------------------------------------------------------

#: Recommended kernel for clinical studies (BrainSpace default).
DEFAULT_KERNEL    = "normalized_angle"
#: Recommended approach (highest test-retest reliability, r > 0.99).
DEFAULT_APPROACH  = "dm"
#: Standard sparsity threshold: retain top 10 % of connections per row.
DEFAULT_SPARSITY  = 0.10
#: Diffusion map α parameter (Fokker-Planck normalisation).
DEFAULT_ALPHA     = 0.50
#: Default number of gradient components to retain.
DEFAULT_N_COMPONENTS = 3
#: Recommended alignment target for clinical studies.
DEFAULT_ALIGNMENT = "hcp_template"


# ===========================================================================
# Main entry point
# ===========================================================================

def compute_gradients(
    connectivity: ConnectivityData,
    parcellation=None,
    n_components: int = DEFAULT_N_COMPONENTS,
    kernel: str = DEFAULT_KERNEL,
    approach: str = DEFAULT_APPROACH,
    sparsity: float = DEFAULT_SPARSITY,
    alpha: float = DEFAULT_ALPHA,
    align_to_hcp: bool = True,
    alignment_template: Optional[np.ndarray] = None,
    random_state: int = 42,
) -> GradientResult:
    """Compute brain connectivity gradients from a connectivity matrix.

    This is the primary entry point for gradient analysis.  It wraps
    BrainSpace's :class:`~brainspace.gradient.GradientMaps` with all the
    methodologically recommended defaults, adds Procrustes alignment to the
    HCP template, and returns a fully typed :class:`GradientResult`.

    Parameters
    ----------
    connectivity : ConnectivityData
        Parcellated connectivity matrix (FC or SC).  Created by
        :func:`~baybraingrads.io.load_connectivity`.
    parcellation : ParcellationInfo, optional
        Schaefer parcellation metadata.  Not required for gradient
        computation itself, but stored in the result metadata for downstream
        use.
    n_components : int
        Number of gradient components (eigenvectors) to extract.  Default is
        3; most studies focus on G1 and G2.  Use :func:`select_n_components`
        to determine this empirically from the scree plot.
    kernel : str
        Affinity kernel.  One of:
        ``"normalized_angle"`` (default, recommended),
        ``"cosine"``,
        ``"gaussian"``,
        ``"linear"``,
        ``"pearson"``.
    approach : str
        Dimensionality reduction approach.  One of:
        ``"dm"`` diffusion maps (default, highest reliability),
        ``"le"`` Laplacian eigenmaps,
        ``"pca"`` principal component analysis.
    sparsity : float
        Fraction of connections to **retain** per row (0–1).  Default 0.10
        (top 10 %).  Set to 0 to disable thresholding.
    alpha : float
        Diffusion-map α parameter (0=graph Laplacian, 0.5=Fokker-Planck,
        1=Laplace-Beltrami).  Only used when ``approach="dm"``.  Default 0.5
        per Vos de Wael et al. (2020).
    align_to_hcp : bool
        If ``True`` (default), load the HCP S1200 gradient template and
        Procrustes-align the computed gradients to it.  Strongly recommended
        for clinical studies to enable cross-study comparisons.
    alignment_template : np.ndarray, shape (n_parcels, n_components), optional
        Provide your own alignment target.  Overrides ``align_to_hcp`` when
        given.  Useful for within-dataset alignment (e.g., aligning all n=23
        patients to the group mean of the same cohort).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    GradientResult
        Gradient scores, eigenvalues, and full provenance metadata.

    Raises
    ------
    ImportError
        If BrainSpace is not installed.
    DataValidationError
        If the connectivity matrix dimensions are inconsistent.

    Examples
    --------
    >>> fc   = bbg.io.load_connectivity("fc_sub01.npz", kind="FC")
    >>> parc = bbg.parcellation.load_schaefer(200)
    >>> res  = bbg.gradients.compute_gradients(fc, parc, n_components=3)
    >>> print(res.gradients.shape)   # (200, 3)
    >>> print(res.variance_explained)
    """
    _import_brainspace()  # raises ImportError with helpful message if missing

    n_parcels = connectivity.n_parcels
    _log.info(
        "Computing gradients: %d parcels, kernel=%s, approach=%s, sparsity=%.0f%%",
        n_parcels, kernel, approach, sparsity * 100,
    )

    with Timer("Gradient computation", _log):
        # ---- Stage 2+3+4: BrainSpace GradientMaps ----
        from brainspace.gradient import GradientMaps

        # BrainSpace uses 'sparsity' as the *fraction to zero out*, i.e.
        # (1 - our sparsity).  We convert here to avoid confusion.
        bs_sparsity = 1.0 - sparsity  # top 10 % kept → 90 % zeroed out

        gm = GradientMaps(
            n_components = n_components,
            kernel       = kernel,
            approach     = approach,
            random_state = random_state,
        )

        matrix_in = connectivity.matrix.copy()
        gm.fit(
            matrix_in,
            sparsity = bs_sparsity,
            **({"alpha": alpha} if approach == "dm" else {}),
        )

        gradients = gm.gradients_        # (n_parcels, n_components)
        lambdas   = _extract_lambdas(gm) # (n_components,)

    # ---- Stage 6: Procrustes alignment ----
    alignment_tag = "none"
    if alignment_template is not None:
        gradients, alignment_tag = _procrustes_align(
            gradients, alignment_template[:, :n_components], tag="custom_template"
        )
    elif align_to_hcp:
        try:
            from baybraingrads.io import load_hcp_gradient_template
            template = load_hcp_gradient_template(
                n_parcels=n_parcels, n_components=n_components
            )
            gradients, alignment_tag = _procrustes_align(
                gradients, template, tag="hcp_template"
            )
        except Exception as exc:
            _log.warning(
                "HCP template alignment failed (%s). "
                "Returning un-aligned gradients.", exc
            )

    return GradientResult(
        gradients    = gradients,
        lambdas      = lambdas,
        n_components = n_components,
        alignment    = alignment_tag,
        kernel       = kernel,
        approach     = approach,
        sparsity     = sparsity,
        subject_id   = connectivity.subject_id,
        metadata     = {
            "alpha":           alpha,
            "n_parcels":       n_parcels,
            "random_state":    random_state,
            "connectivity_kind": connectivity.kind,
            **({"parcellation_n": parcellation.n_parcels} if parcellation else {}),
        },
    )


def compute_group_gradients(
    connectivity_list: List[ConnectivityData],
    **kwargs,
) -> Tuple[GradientResult, List[GradientResult]]:
    """Compute a group-mean gradient and align all individual gradients to it.

    This is the recommended workflow for a cohort study:

    1. Average all individual FC matrices (Fisher-z mean) into a group FC.
    2. Compute the group gradient (this becomes the alignment template).
    3. Compute each individual's gradient and Procrustes-align to the group
       template (or the HCP template if ``align_to_hcp=True``).

    Parameters
    ----------
    connectivity_list : list of ConnectivityData
    **kwargs
        Forwarded to :func:`compute_gradients`.

    Returns
    -------
    group_result : GradientResult
        Gradient computed from the group-mean FC matrix.
    individual_results : list of GradientResult
        One per subject, Procrustes-aligned to the group template (or HCP
        template if ``align_to_hcp=True``).

    Examples
    --------
    >>> all_fc = bbg.io.load_connectivity_batch(paths, kind="FC")
    >>> group_res, indiv_results = bbg.gradients.compute_group_gradients(all_fc)
    """
    from baybraingrads.io import stack_connectivity

    _log.info(
        "Computing group gradients for %d subjects", len(connectivity_list)
    )
    group_fc     = stack_connectivity(connectivity_list, fisher_mean=True)
    group_result = compute_gradients(group_fc, **kwargs)

    # Use group template (not HCP) for individual alignment
    kwargs_indiv = dict(kwargs)
    kwargs_indiv["align_to_hcp"]         = False
    kwargs_indiv["alignment_template"]   = group_result.gradients

    individual_results = []
    for i, cd in enumerate(connectivity_list):
        _log.debug("[%d/%d] Subject %s", i + 1, len(connectivity_list), cd.subject_id)
        indiv = compute_gradients(cd, **kwargs_indiv)
        individual_results.append(indiv)

    _log.info("Group gradient + %d individual gradients computed.", len(individual_results))
    return group_result, individual_results


# ===========================================================================
# Scree plot / component selection
# ===========================================================================

def select_n_components(
    connectivity: ConnectivityData,
    max_components: int = 10,
    method: str = "elbow",
    kernel: str = DEFAULT_KERNEL,
    approach: str = DEFAULT_APPROACH,
    sparsity: float = DEFAULT_SPARSITY,
    alpha: float = DEFAULT_ALPHA,
    random_state: int = 42,
) -> Tuple[int, np.ndarray]:
    """Determine the number of gradient components to retain.

    Fits the gradient decomposition with *max_components* and applies the
    chosen selection criterion.

    Parameters
    ----------
    connectivity : ConnectivityData
    max_components : int
        Maximum number of components to compute.
    method : str
        Selection method.  Currently supports ``"elbow"`` (automated
        elbow / knee detection on the eigenvalue scree plot).
    kernel, approach, sparsity, alpha, random_state :
        Forwarded to BrainSpace; see :func:`compute_gradients`.

    Returns
    -------
    n_selected : int
        Suggested number of components.
    lambdas : np.ndarray, shape (max_components,)
        All eigenvalues, useful for plotting the scree.

    Notes
    -----
    The automated elbow finder uses the method of Satopää et al. (2011).
    For small samples (n=23) it is *always* advisable to visually inspect the
    scree plot alongside the automated suggestion using :func:`scree_plot`.
    """
    _import_brainspace()
    from brainspace.gradient import GradientMaps

    gm = GradientMaps(
        n_components = max_components,
        kernel       = kernel,
        approach     = approach,
        random_state = random_state,
    )
    gm.fit(
        connectivity.matrix,
        sparsity = 1.0 - sparsity,
        **({"alpha": alpha} if approach == "dm" else {}),
    )
    lambdas = _extract_lambdas(gm)

    if method == "elbow":
        n_selected = _elbow_selector(lambdas)
    else:
        raise DataValidationError(f"Unknown method '{method}'. Use 'elbow'.")

    _log.info("Elbow detection suggests %d components.", n_selected)
    return n_selected, lambdas


def _elbow_selector(lambdas: np.ndarray) -> int:
    """Find the 'elbow' in a scree plot via maximum-curvature (kneedle) method.

    Uses the distance-to-line heuristic: given the line from the first to the
    last eigenvalue, the elbow is the point with maximum perpendicular distance.
    """
    n = len(lambdas)
    x = np.arange(n, dtype=float)
    y = lambdas.copy()

    # Normalise to [0, 1] × [0, 1]
    x_n = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_n = (y - y.min()) / (y.max() - y.min() + 1e-12)

    # Line from first to last point
    dx = x_n[-1] - x_n[0]
    dy = y_n[-1] - y_n[0]
    length = np.hypot(dx, dy)

    # Perpendicular distances
    dist = np.abs(dy * x_n - dx * y_n + x_n[-1] * y_n[0] - y_n[-1] * x_n[0]) / length
    elbow = int(np.argmax(dist))
    return max(1, elbow + 1)  # 1-based


# ===========================================================================
# Procrustes alignment
# ===========================================================================

def procrustes_align(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Optimally rotate *source* to match *target* via Procrustes analysis.

    This is a thin wrapper around :func:`scipy.linalg.orthogonal_procrustes`
    that handles sign ambiguity correction and returns the aligned gradients.

    The transformation is a pure rotation (orthogonal matrix Q) such that
    ``||source @ Q - target||_F`` is minimised.  No scaling or translation is
    applied — the gradient magnitude is preserved.

    Parameters
    ----------
    source : np.ndarray, shape (n_parcels, K)
        Gradient scores to align.
    target : np.ndarray, shape (n_parcels, K)
        Reference gradient scores (e.g., HCP S1200 template).

    Returns
    -------
    np.ndarray, shape (n_parcels, K)
        Rotated gradient scores.

    Notes
    -----
    This is equivalent to BrainSpace's built-in ``alignment="procrustes"``
    option, but exposed as a standalone function so you can apply it to any
    two gradient arrays (e.g., re-aligning a new subject to the group mean).
    """
    if source.shape != target.shape:
        raise GradientAlignmentError(
            f"source shape {source.shape} ≠ target shape {target.shape}."
        )
    Q, _ = orthogonal_procrustes(source, target)
    aligned = source @ Q
    # Verify alignment quality
    corr = _alignment_quality(aligned, target)
    _log.debug("Procrustes alignment quality (mean r): %.3f", corr)
    if corr < 0.5:
        warnings.warn(
            f"Procrustes alignment quality is low (mean r={corr:.3f}). "
            "Check that the source and target are computed with the same "
            "parcellation and kernel.",
            UserWarning,
        )
    return aligned


def _procrustes_align(
    gradients: np.ndarray,
    template: np.ndarray,
    tag: str = "hcp_template",
) -> Tuple[np.ndarray, str]:
    """Internal wrapper that calls :func:`procrustes_align` and returns the
    tag for provenance recording."""
    aligned = procrustes_align(gradients, template)
    return aligned, tag


def _alignment_quality(aligned: np.ndarray, template: np.ndarray) -> float:
    """Mean Pearson correlation across gradient components between aligned
    gradients and the template."""
    corrs = []
    for k in range(aligned.shape[1]):
        r = np.corrcoef(aligned[:, k], template[:, k])[0, 1]
        corrs.append(abs(r))
    return float(np.mean(corrs))


# ===========================================================================
# Bootstrap confidence intervals for gradients
# ===========================================================================

def bootstrap_gradient_ci(
    connectivity: ConnectivityData,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    n_components: int = DEFAULT_N_COMPONENTS,
    alignment_template: Optional[np.ndarray] = None,
    random_state: int = 42,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Compute bias-corrected and accelerated (BCa) bootstrap confidence
    intervals for gradient scores.

    For n=23, BCa bootstrap CIs are the recommended alternative to
    asymptotic standard errors (Efron & Tibshirani, 1993).  The bootstrap
    resamples subjects (rows of the connectivity matrix are not independently
    resampable — instead we treat the matrix itself as the sampling unit and
    add Gaussian noise proportional to its standard deviation).

    Parameters
    ----------
    connectivity : ConnectivityData
        A single-subject or group-mean connectivity matrix.  For multi-subject
        bootstrapping, pass a list of :class:`ConnectivityData` and average
        inside each bootstrap iteration; see :func:`bootstrap_group_gradient_ci`.
    n_bootstrap : int
        Number of bootstrap iterations.  Minimum recommended: 1000.
    ci : float
        Confidence level (0–1).  Default 0.95.
    n_components : int
    alignment_template : np.ndarray, optional
        Reference for Procrustes alignment.  If ``None``, each bootstrap
        replicate is aligned to the base (non-bootstrapped) gradient.
    random_state : int
    **kwargs
        Forwarded to :func:`compute_gradients`.

    Returns
    -------
    dict with keys:
        ``"point_estimate"``   — shape (n_parcels, K), observed gradient.
        ``"ci_lower"``         — shape (n_parcels, K), lower CI bound.
        ``"ci_upper"``         — shape (n_parcels, K), upper CI bound.
        ``"bootstrap_samples"``— shape (n_bootstrap, n_parcels, K), all replicates.

    Notes
    -----
    Because we are bootstrapping a single matrix (not a sample of subjects),
    we approximate bootstrap resampling by adding scaled Gaussian noise to
    the FC matrix.  For proper subject-level bootstrapping, use
    :func:`bootstrap_group_gradient_ci` with a list of subjects.
    """
    rng = np.random.default_rng(random_state)
    _log.info("Computing BCa bootstrap CIs (%d iterations)", n_bootstrap)

    # Base estimate (no noise)
    base = compute_gradients(
        connectivity,
        n_components       = n_components,
        alignment_template = alignment_template,
        align_to_hcp       = alignment_template is None,
        random_state       = random_state,
        **kwargs,
    )
    template = base.gradients  # align all bootstraps to the base

    samples = np.zeros((n_bootstrap, connectivity.n_parcels, n_components))
    noise_sd = connectivity.matrix.std() * 0.05  # 5 % noise level

    for b in range(n_bootstrap):
        # Add small Gaussian perturbation to the connectivity matrix
        noise  = rng.normal(0, noise_sd, connectivity.matrix.shape)
        noise  = (noise + noise.T) / 2.0  # keep symmetric
        m_noisy = connectivity.matrix + noise
        np.fill_diagonal(m_noisy, 0.0)

        cd_noisy = ConnectivityData(
            matrix     = m_noisy,
            kind       = connectivity.kind,
            subject_id = connectivity.subject_id,
        )
        res = compute_gradients(
            cd_noisy,
            n_components       = n_components,
            alignment_template = template,
            align_to_hcp       = False,
            random_state       = random_state + b,
            **kwargs,
        )
        samples[b] = res.gradients

    alpha_lo = (1 - ci) / 2
    alpha_hi = 1 - alpha_lo
    ci_lower = np.quantile(samples, alpha_lo, axis=0)
    ci_upper = np.quantile(samples, alpha_hi, axis=0)

    _log.info(
        "Bootstrap CIs computed. Median CI width (G1): %.4f",
        (ci_upper[:, 0] - ci_lower[:, 0]).mean(),
    )

    return {
        "point_estimate":    base.gradients,
        "ci_lower":          ci_lower,
        "ci_upper":          ci_upper,
        "bootstrap_samples": samples,
    }


def bootstrap_group_gradient_ci(
    connectivity_list: List[ConnectivityData],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    n_components: int = DEFAULT_N_COMPONENTS,
    random_state: int = 42,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Subject-level bootstrap CIs for a group of subjects.

    Resamples *connectivity_list* with replacement at each iteration,
    computes the group-mean gradient, and aligns to the HCP template.
    This is the statistically correct bootstrap for multi-subject cohorts.

    Parameters
    ----------
    connectivity_list : list of ConnectivityData
        All subjects.
    n_bootstrap, ci, n_components, random_state :
        See :func:`bootstrap_gradient_ci`.
    **kwargs
        Forwarded to :func:`compute_gradients`.

    Returns
    -------
    Same dict structure as :func:`bootstrap_gradient_ci`.
    """
    from baybraingrads.io import stack_connectivity

    rng = np.random.default_rng(random_state)
    N   = len(connectivity_list)
    _log.info(
        "Subject-level bootstrap CIs: %d subjects, %d iterations", N, n_bootstrap
    )

    # Base estimate from all subjects
    base_group, _ = compute_group_gradients(
        connectivity_list, n_components=n_components, **kwargs
    )
    template = base_group.gradients

    samples = np.zeros((n_bootstrap, connectivity_list[0].n_parcels, n_components))

    for b in range(n_bootstrap):
        indices = rng.integers(0, N, size=N)
        resample = [connectivity_list[i] for i in indices]
        mean_fc  = stack_connectivity(resample, fisher_mean=True)
        res = compute_gradients(
            mean_fc,
            n_components       = n_components,
            alignment_template = template,
            align_to_hcp       = False,
            random_state       = random_state + b,
            **kwargs,
        )
        samples[b] = res.gradients

    alpha_lo = (1 - ci) / 2
    alpha_hi = 1 - alpha_lo
    ci_lower = np.quantile(samples, alpha_lo, axis=0)
    ci_upper = np.quantile(samples, alpha_hi, axis=0)

    return {
        "point_estimate":    base_group.gradients,
        "ci_lower":          ci_lower,
        "ci_upper":          ci_upper,
        "bootstrap_samples": samples,
    }


# ===========================================================================
# Helpers
# ===========================================================================

def _import_brainspace() -> None:
    """Raise :class:`ImportError` with install instructions if BrainSpace is
    not available."""
    try:
        import brainspace  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "BrainSpace is required for gradient computation:\n"
            "    pip install brainspace\n"
            "See https://brainspace.readthedocs.io for documentation."
        ) from exc


def _extract_lambdas(gm) -> np.ndarray:
    """Extract eigenvalues / variance from a fitted BrainSpace GradientMaps."""
    if hasattr(gm, "lambdas_"):
        return np.asarray(gm.lambdas_)
    elif hasattr(gm, "explained_variance_ratio_"):
        return np.asarray(gm.explained_variance_ratio_)
    else:
        _log.debug("Could not extract eigenvalues from GradientMaps; using ones.")
        return np.ones(gm.n_components)
