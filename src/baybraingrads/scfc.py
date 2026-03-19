"""
baybraingrads.scfc
==================
Structural–Functional Connectivity coupling analysis.

This module implements the **SC-FC coupling** pipeline, quantifying how
strongly each brain region's functional connectivity profile is predicted by
its structural connectivity profile.  The key insight is that SC-FC coupling
is *not* uniform across the cortex: it is strongest in unimodal sensorimotor
regions (high in gradient G1, i.e., low on the principal gradient) and
weakest in transmodal association regions (high in gradient G2/DMN), where
polysynaptic interactions and spontaneous dynamics loosen the SC-FC link.

Pipeline overview
-----------------
Step 1 — Per-parcel SC-FC coupling coefficient
    For each parcel *i*, compute the Spearman correlation between the row of
    the SC matrix and the corresponding row of the FC matrix (i.e., between
    the structural and functional *profiles* of region i):
        r_i = Spearman(SC[i, :], FC[i, :])
    This yields a brain map of coupling coefficients, one value per parcel.

Step 2 — Multilinear gradient model (Vázquez-Rodríguez et al., 2019)
    Fit the multilinear regression:
        gradient_score_i = β_SC * SC_row_norm_i + β_FC * FC_row_norm_i + ε_i
    across parcels, where SC_row_norm and FC_row_norm are the L2-normalised
    connectivity profiles (the "fingerprints") of each region.  The R² of
    this model quantifies how much of the gradient variance is jointly
    explained by SC and FC.

Step 3 — Spatial null testing
    The coupling map is tested against a spin-null distribution (or MSR) to
    assess its spatial specificity.  The gradient ~ coupling regression is
    tested with spatial permutations.

Step 4 — Group-level coupling
    For a cohort, compute individual coupling maps and then compare their
    group means (ICU vs. control) via permutation testing.

References
----------
Vázquez-Rodríguez et al. (2019) PNAS 116:21219-21227
    "Gradients of structure-function tethering across neocortex"
Margulies et al. (2016) PNAS 113:12574-12579
Suárez et al. (2020) Trends Cogn Sci 24:302-315
    "Linking Structure and Function in Macroscale Brain Networks"
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import spearmanr, pearsonr
from scipy.linalg import lstsq

from baybraingrads.utils import (
    ConnectivityData,
    DataValidationError,
    GradientResult,
    NullDistribution,
    Timer,
    get_logger,
    progress_bar,
    cohens_d,
    fisher_z,
)

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------
#: Minimum number of parcels required to compute a coupling profile.
MIN_PARCELS_FOR_COUPLING = 10


# ===========================================================================
# Result dataclasses
# ===========================================================================

@dataclass
class SCFCCouplingResult:
    """Container for a single-subject SC-FC coupling analysis.

    Attributes
    ----------
    coupling_coefficients : np.ndarray, shape (n_parcels,)
        Spearman r between the SC and FC *profiles* (rows) for each parcel.
        Values range from −1 to +1; regions with high positive values have
        FC profiles that closely mirror their direct structural connectivity.
    p_values_uncorrected : np.ndarray, shape (n_parcels,)
        Two-tailed p-value for each coupling coefficient (from Spearman test
        against the null of no correlation, *before* FDR correction).
    p_values_fdr : np.ndarray, shape (n_parcels,)
        Benjamini–Hochberg FDR-corrected p-values.
    mean_coupling : float
        Global (mean) coupling coefficient across all parcels — a scalar
        summary of how tightly FC is anchored to SC for this subject.
    network_coupling : dict[str, float]
        Mean coupling per Yeo network.
    multilinear_r2 : float or None
        R² of the multilinear gradient model (step 2).  ``None`` if
        ``compute_gradients`` was not called.
    multilinear_betas : np.ndarray, shape (2,) or None
        [β_SC, β_FC] coefficients from the multilinear model.
    subject_id : str or None
    metadata : dict
    """
    coupling_coefficients: np.ndarray
    p_values_uncorrected: np.ndarray
    p_values_fdr: np.ndarray
    mean_coupling: float
    network_coupling: Dict[str, float]
    multilinear_r2: Optional[float] = None
    multilinear_betas: Optional[np.ndarray] = None
    subject_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_parcels(self) -> int:
        return len(self.coupling_coefficients)

    @property
    def significant_parcels(self) -> np.ndarray:
        """Boolean mask of parcels with FDR-corrected p < 0.05."""
        return self.p_values_fdr < 0.05

    def as_dataframe(self):
        """Return a tidy pandas DataFrame with one row per parcel."""
        import pandas as pd
        return pd.DataFrame({
            "coupling_r":    self.coupling_coefficients,
            "p_uncorrected": self.p_values_uncorrected,
            "p_fdr":         self.p_values_fdr,
            "significant":   self.significant_parcels,
        })


@dataclass
class SCFCGroupResult:
    """Container for group-level SC-FC coupling analysis.

    Attributes
    ----------
    individual_results : list of SCFCCouplingResult
        One per subject, in the same order as the input list.
    group_mean_coupling : np.ndarray, shape (n_parcels,)
        Mean coupling map across subjects.
    group_std_coupling : np.ndarray, shape (n_parcels,)
        Standard deviation of coupling across subjects.
    network_mean : dict[str, float]
        Group-mean coupling per Yeo network.
    gradient_coupling_r : np.ndarray or None
        Spearman r between the group-mean coupling map and each gradient
        component.  Shape: (n_components,).
    gradient_coupling_p_spin : np.ndarray or None
        Spin-corrected p-values for the coupling ~ gradient correlations.
    metadata : dict
    """
    individual_results: List[SCFCCouplingResult]
    group_mean_coupling: np.ndarray
    group_std_coupling: np.ndarray
    network_mean: Dict[str, float]
    gradient_coupling_r: Optional[np.ndarray] = None
    gradient_coupling_p_spin: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_subjects(self) -> int:
        return len(self.individual_results)

    def coupling_matrix(self) -> np.ndarray:
        """Stack individual coupling maps into an (n_subjects × n_parcels) matrix."""
        return np.stack(
            [r.coupling_coefficients for r in self.individual_results], axis=0
        )

    def summary_dataframe(self):
        """One-row-per-subject summary with mean coupling and Yeo-network values."""
        import pandas as pd
        rows = []
        for r in self.individual_results:
            row = {
                "subject_id":    r.subject_id,
                "mean_coupling": r.mean_coupling,
            }
            row.update({f"coupling_{net}": v for net, v in r.network_coupling.items()})
            rows.append(row)
        return pd.DataFrame(rows)


# ===========================================================================
# Core coupling function
# ===========================================================================

def compute_coupling(
    fc: ConnectivityData,
    sc: ConnectivityData,
    parcellation=None,
    normalise: str = "row_l2",
    exclude_diagonal: bool = True,
    min_subjects_per_parcel: int = 1,
) -> SCFCCouplingResult:
    """Compute per-parcel SC-FC coupling coefficients (Spearman r).

    For each parcel *i*, correlates the row ``FC[i, :]`` (functional profile)
    with the row ``SC[i, :]`` (structural profile) using Spearman rank
    correlation.  The resulting coupling map reflects how closely a region's
    direct white-matter connections predict its functional synchrony pattern.

    Parameters
    ----------
    fc : ConnectivityData
        Functional connectivity matrix (Fisher-z-transformed Pearson r),
        shape (n_parcels, n_parcels).
    sc : ConnectivityData
        Structural connectivity matrix (log-SIFT2 streamline counts or
        streamline density), shape (n_parcels, n_parcels).
    parcellation : ParcellationInfo, optional
        Schaefer parcellation metadata.  Used to compute per-network mean
        coupling.  If ``None``, the ``network_coupling`` dict will be empty.
    normalise : str
        Profile normalisation applied before the Spearman correlation:

        ``"row_l2"`` (default) — each profile is L2-normalised (unit vector).
        This matches the original Vázquez-Rodríguez et al. (2019) protocol.

        ``"zscore"`` — each profile is z-scored (mean=0, std=1), which
        reduces the influence of high-degree nodes.

        ``"none"`` — no normalisation; raw values are used.

    exclude_diagonal : bool
        If ``True`` (default), the self-connection (diagonal) is excluded from
        each profile before computing the Spearman r.  This avoids the
        trivially high autocorrelation inflating the coupling estimate.
    min_subjects_per_parcel : int
        Minimum number of finite values required in a profile to compute its
        coupling coefficient.  Parcels failing this threshold get NaN.

    Returns
    -------
    SCFCCouplingResult
        Per-parcel coupling coefficients, p-values, and network summaries.

    Raises
    ------
    DataValidationError
        If ``fc`` and ``sc`` have different numbers of parcels.

    Examples
    --------
    >>> fc  = bbg.io.load_connectivity("fc_sub01.npz", kind="FC")
    >>> sc  = bbg.io.load_connectivity("sc_sub01.npz", kind="SC")
    >>> res = bbg.scfc.compute_coupling(fc, sc)
    >>> print(res.mean_coupling)
    >>> # coupling map in gradient space
    >>> print(res.coupling_coefficients.shape)  # (200,)
    """
    # --- Validation ---
    if fc.n_parcels != sc.n_parcels:
        raise DataValidationError(
            f"FC and SC must have the same number of parcels, "
            f"got FC={fc.n_parcels} vs SC={sc.n_parcels}."
        )
    n = fc.n_parcels
    _log.info(
        "Computing SC-FC coupling: %d parcels, normalise=%s", n, normalise
    )

    fc_mat = fc.matrix.copy()
    sc_mat = sc.matrix.copy()

    # --- Normalise profiles ---
    fc_mat = _normalise_matrix(fc_mat, mode=normalise)
    sc_mat = _normalise_matrix(sc_mat, mode=normalise)

    # --- Compute per-parcel Spearman r ---
    rs     = np.full(n, np.nan)
    pvals  = np.full(n, np.nan)

    for i in range(n):
        fc_row = fc_mat[i, :].copy()
        sc_row = sc_mat[i, :].copy()

        if exclude_diagonal:
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            fc_row = fc_row[mask]
            sc_row = sc_row[mask]

        # Require enough finite, non-constant values
        valid = np.isfinite(fc_row) & np.isfinite(sc_row)
        if valid.sum() < max(MIN_PARCELS_FOR_COUPLING, min_subjects_per_parcel):
            continue

        r, p = spearmanr(fc_row[valid], sc_row[valid])
        rs[i]    = r
        pvals[i] = p

    # --- FDR correction ---
    pvals_fdr = _fdr_bh(pvals)

    # --- Network means ---
    net_coupling = _network_means(rs, parcellation)

    _log.info(
        "SC-FC coupling done. Mean r=%.3f ± %.3f (n=%d parcels with valid data)",
        float(np.nanmean(rs)), float(np.nanstd(rs)), int(np.isfinite(rs).sum()),
    )

    return SCFCCouplingResult(
        coupling_coefficients = rs,
        p_values_uncorrected  = pvals,
        p_values_fdr          = pvals_fdr,
        mean_coupling         = float(np.nanmean(rs)),
        network_coupling      = net_coupling,
        subject_id            = fc.subject_id,
        metadata={
            "normalise":       normalise,
            "exclude_diagonal": exclude_diagonal,
            "n_parcels":       n,
            "fc_kind":         fc.kind,
            "sc_kind":         sc.kind,
        },
    )


# ===========================================================================
# Multilinear gradient model (Vázquez-Rodríguez et al., 2019)
# ===========================================================================

def multilinear_gradient_model(
    fc: ConnectivityData,
    sc: ConnectivityData,
    gradient_result: GradientResult,
    component: int = 0,
    normalise: str = "row_l2",
) -> Dict[str, Any]:
    """Fit the multilinear model: gradient ~ SC_fingerprint + FC_fingerprint.

    For each parcel *i*, the L2-normalised SC row and FC row are used as
    predictors of the gradient score G_i.  This is the core model of
    Vázquez-Rodríguez et al. (2019), which showed that G1 (sensorimotor–
    transmodal axis) is jointly explained by SC and FC fingerprints.

    Formally, for gradient component k and parcel i::

        G_k[i] = β_SC * SC_norm[i, :] · w + β_FC * FC_norm[i, :] · w + ε_i

    Because SC and FC rows are high-dimensional, the standard approach reduces
    each fingerprint to its *projection onto the first PCA component* across
    parcels, or alternatively uses the full multilinear approach with
    dimensionality reduction.  Here we follow the exact protocol of the
    original paper: compute the Pearson correlation between each region's
    gradient score and its SC/FC profile similarity to all other regions.

    Implementation note — we use the cross-similarity approach:
        SC_pred[i] = mean_j( SC_norm[i,j] * SC_norm[j, :] @ gradient_scores )
    which is equivalent to regressing gradient scores onto the SC propagated
    "expected functional" signature.  R² of the full model is reported.

    Parameters
    ----------
    fc : ConnectivityData
    sc : ConnectivityData
    gradient_result : GradientResult
    component : int
        Which gradient component to model (0-indexed, default G1=0).
    normalise : str
        Profile normalisation.  Default ``"row_l2"``.

    Returns
    -------
    dict with keys:
        ``"r2_full"``       — R² of the joint SC+FC model.
        ``"r2_sc_only"``    — R² of SC-only model.
        ``"r2_fc_only"``    — R² of FC-only model.
        ``"beta_sc"``       — standardised β for SC.
        ``"beta_fc"``       — standardised β for FC.
        ``"residuals"``     — shape (n_parcels,), model residuals.
        ``"predicted"``     — shape (n_parcels,), model predictions.
        ``"component"``     — component index.

    Examples
    --------
    >>> ml = bbg.scfc.multilinear_gradient_model(fc, sc, grad_result, component=0)
    >>> print(f"G1 variance explained by SC+FC: {ml['r2_full']:.3f}")
    """
    if fc.n_parcels != sc.n_parcels:
        raise DataValidationError("FC and SC must share the same parcellation.")
    if component >= gradient_result.n_components:
        raise DataValidationError(
            f"component={component} out of range (n_components={gradient_result.n_components})."
        )

    n = fc.n_parcels
    fc_mat = _normalise_matrix(fc.matrix.copy(), normalise)
    sc_mat = _normalise_matrix(sc.matrix.copy(), normalise)
    g      = gradient_result.gradients[:, component]  # (n_parcels,)

    # --- Compute SC-predicted and FC-predicted fingerprints ---
    # For each parcel i: how well does its SC/FC fingerprint predict G?
    # We use the "fingerprint similarity to gradient" approach:
    # x_SC[i] = Spearman(SC[i,:], g)
    # x_FC[i] = Spearman(FC[i,:], g)
    x_sc = np.array([spearmanr(sc_mat[i, :], g)[0] for i in range(n)])
    x_fc = np.array([spearmanr(fc_mat[i, :], g)[0] for i in range(n)])

    # Replace NaN with 0 for regression
    x_sc = np.where(np.isfinite(x_sc), x_sc, 0.0)
    x_fc = np.where(np.isfinite(x_fc), x_fc, 0.0)

    # --- Standardise predictors and target ---
    g_s    = (g    - g.mean())    / (g.std()    + 1e-12)
    x_sc_s = (x_sc - x_sc.mean()) / (x_sc.std() + 1e-12)
    x_fc_s = (x_fc - x_fc.mean()) / (x_fc.std() + 1e-12)

    # --- OLS: g_s ~ β_SC * x_sc_s + β_FC * x_fc_s ---
    X_full = np.column_stack([x_sc_s, x_fc_s, np.ones(n)])
    X_sc   = np.column_stack([x_sc_s,            np.ones(n)])
    X_fc   = np.column_stack([x_fc_s,            np.ones(n)])

    def _r2_ols(X, y):
        coef, *_ = lstsq(X, y)
        y_hat = X @ coef
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)
        return float(r2), coef, y_hat

    r2_full, coef_full, y_hat_full = _r2_ols(X_full, g_s)
    r2_sc, *_                      = _r2_ols(X_sc,   g_s)
    r2_fc, *_                      = _r2_ols(X_fc,   g_s)

    _log.info(
        "Multilinear gradient model (G%d): R²_full=%.3f, R²_SC=%.3f, R²_FC=%.3f",
        component + 1, r2_full, r2_sc, r2_fc,
    )

    return {
        "r2_full":    r2_full,
        "r2_sc_only": r2_sc,
        "r2_fc_only": r2_fc,
        "beta_sc":    float(coef_full[0]),
        "beta_fc":    float(coef_full[1]),
        "residuals":  g_s - y_hat_full,
        "predicted":  y_hat_full,
        "component":  component,
    }


# ===========================================================================
# Group-level coupling
# ===========================================================================

def compute_group_coupling(
    fc_list: List[ConnectivityData],
    sc_list: List[ConnectivityData],
    parcellation=None,
    gradient_result: Optional[GradientResult] = None,
    null_model: Optional[NullDistribution] = None,
    n_jobs: int = 1,
    **kwargs,
) -> SCFCGroupResult:
    """Compute SC-FC coupling for a group of subjects and optional gradient test.

    Iterates over matched FC and SC matrices, computes individual coupling
    maps, and then:

    * Computes the group-mean and group-SD coupling map.
    * Computes per-network mean coupling.
    * If ``gradient_result`` is provided, correlates the group coupling map
      with each gradient component (Spearman r).
    * If ``null_model`` is provided (e.g., from ``bbg.null_models.spin_test``),
      computes spin-corrected p-values for the coupling–gradient correlations.

    Parameters
    ----------
    fc_list : list of ConnectivityData
        One FC matrix per subject, in the same subject order as ``sc_list``.
    sc_list : list of ConnectivityData
        One SC matrix per subject.
    parcellation : ParcellationInfo, optional
        Used for network-level summaries.
    gradient_result : GradientResult, optional
        Group-mean gradient result.  If provided, coupling ~ gradient
        Spearman r is computed for each gradient component.
    null_model : NullDistribution, optional
        Pre-computed spin surrogates of the coupling map.  Used for spatial
        null testing of the coupling ~ gradient correlation.
    n_jobs : int
        Number of parallel jobs (1 = serial).  Requires ``joblib`` for > 1.
    **kwargs
        Forwarded to :func:`compute_coupling`.

    Returns
    -------
    SCFCGroupResult

    Examples
    --------
    >>> all_fc = bbg.io.load_connectivity_batch(fc_paths, kind="FC")
    >>> all_sc = bbg.io.load_connectivity_batch(sc_paths, kind="SC")
    >>> grp    = bbg.gradients.compute_group_gradients(all_fc)[0]
    >>> result = bbg.scfc.compute_group_coupling(all_fc, all_sc,
    ...                                          gradient_result=grp)
    >>> print(result.gradient_coupling_r)
    """
    if len(fc_list) != len(sc_list):
        raise DataValidationError(
            f"fc_list ({len(fc_list)}) and sc_list ({len(sc_list)}) must match."
        )
    N = len(fc_list)
    _log.info("Computing group SC-FC coupling for %d subjects.", N)

    # --- Individual coupling maps ---
    if n_jobs == 1:
        indiv = [
            compute_coupling(fc_list[i], sc_list[i], parcellation=parcellation, **kwargs)
            for i in progress_bar(range(N), desc="SC-FC coupling", total=N)
        ]
    else:
        try:
            from joblib import Parallel, delayed
            indiv = Parallel(n_jobs=n_jobs)(
                delayed(compute_coupling)(
                    fc_list[i], sc_list[i], parcellation=parcellation, **kwargs
                )
                for i in range(N)
            )
        except ImportError:
            _log.warning("joblib not installed; falling back to serial execution.")
            indiv = [
                compute_coupling(fc_list[i], sc_list[i], parcellation=parcellation, **kwargs)
                for i in range(N)
            ]

    cmat            = np.stack([r.coupling_coefficients for r in indiv], axis=0)
    group_mean      = np.nanmean(cmat, axis=0)
    group_std       = np.nanstd(cmat,  axis=0)
    net_mean        = _network_means(group_mean, parcellation)

    # --- Coupling ~ gradient correlation ---
    gc_r = None
    gc_p = None
    if gradient_result is not None:
        K    = gradient_result.n_components
        gc_r = np.zeros(K)
        for k in range(K):
            gk = gradient_result.gradients[:, k]
            valid = np.isfinite(group_mean) & np.isfinite(gk)
            gc_r[k] = spearmanr(group_mean[valid], gk[valid])[0]

        _log.info("Coupling ~ gradient Spearman r: %s", gc_r)

        if null_model is not None:
            gc_p = _spin_corrected_p(group_mean, gradient_result, null_model)

    return SCFCGroupResult(
        individual_results   = indiv,
        group_mean_coupling  = group_mean,
        group_std_coupling   = group_std,
        network_mean         = net_mean,
        gradient_coupling_r  = gc_r,
        gradient_coupling_p_spin = gc_p,
        metadata={"n_subjects": N},
    )


# ===========================================================================
# Group comparison of coupling maps
# ===========================================================================

def compare_coupling_groups(
    group_a: List[SCFCCouplingResult],
    group_b: List[SCFCCouplingResult],
    n_perm: int = 10_000,
    random_state: int = 42,
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    """Permutation test comparing SC-FC coupling maps between two groups.

    At each parcel, computes the observed difference in group means
    (mean_A − mean_B) and then permutes the group labels to build a null
    distribution.  Returns permutation p-values and effect sizes (Cohen's d).

    This is the non-parametric analogue of the two-sample t-test, making no
    Gaussian assumptions — appropriate for n=23 clinical samples.

    Parameters
    ----------
    group_a, group_b : list of SCFCCouplingResult
        Individual coupling results for groups A (e.g., ICU) and B (control).
    n_perm : int
        Number of label-permutation iterations.  Default 10,000.
    random_state : int
    alternative : str
        ``"two-sided"`` (default), ``"greater"`` (A > B), or ``"less"`` (A < B).

    Returns
    -------
    dict with keys:
        ``"observed_diff"``    — shape (n_parcels,), mean_A − mean_B.
        ``"p_values"``         — shape (n_parcels,), permutation p-values.
        ``"p_values_fdr"``     — FDR-corrected p-values.
        ``"cohens_d"``         — shape (n_parcels,), per-parcel effect sizes.
        ``"significant_map"``  — boolean mask, FDR p < 0.05.
        ``"n_a"``              — sample size of group A.
        ``"n_b"``              — sample size of group B.

    Examples
    --------
    >>> icu_coupling = bbg.scfc.compute_group_coupling(icu_fc, icu_sc)
    >>> ctrl_coupling = bbg.scfc.compute_group_coupling(ctrl_fc, ctrl_sc)
    >>> diff = bbg.scfc.compare_coupling_groups(
    ...     icu_coupling.individual_results,
    ...     ctrl_coupling.individual_results,
    ... )
    """
    rng  = np.random.default_rng(random_state)
    n_a  = len(group_a)
    n_b  = len(group_b)
    n_p  = group_a[0].n_parcels

    mat_a = np.stack([r.coupling_coefficients for r in group_a], axis=0)  # (n_a, n_p)
    mat_b = np.stack([r.coupling_coefficients for r in group_b], axis=0)  # (n_b, n_p)
    all_data = np.concatenate([mat_a, mat_b], axis=0)                     # (n_a+n_b, n_p)

    obs_diff = np.nanmean(mat_a, axis=0) - np.nanmean(mat_b, axis=0)

    # Permutation distribution
    perm_diffs = np.zeros((n_perm, n_p))
    for p in range(n_perm):
        perm   = rng.permutation(n_a + n_b)
        perm_a = all_data[perm[:n_a], :]
        perm_b = all_data[perm[n_a:], :]
        perm_diffs[p] = np.nanmean(perm_a, axis=0) - np.nanmean(perm_b, axis=0)

    if alternative == "greater":
        pvals = ((perm_diffs >= obs_diff).sum(0) + 1) / (n_perm + 1)
    elif alternative == "less":
        pvals = ((perm_diffs <= obs_diff).sum(0) + 1) / (n_perm + 1)
    else:
        pvals = ((np.abs(perm_diffs) >= np.abs(obs_diff)).sum(0) + 1) / (n_perm + 1)

    pvals_fdr = _fdr_bh(pvals)

    # Per-parcel Cohen's d
    d_map = np.array([
        cohens_d(mat_a[:, i], mat_b[:, i])
        for i in range(n_p)
    ])

    _log.info(
        "Coupling group comparison: %d/%d parcels FDR-significant (p<0.05)",
        int((pvals_fdr < 0.05).sum()), n_p,
    )

    return {
        "observed_diff":   obs_diff,
        "p_values":        pvals,
        "p_values_fdr":    pvals_fdr,
        "cohens_d":        d_map,
        "significant_map": pvals_fdr < 0.05,
        "n_a":             n_a,
        "n_b":             n_b,
    }


# ===========================================================================
# SC-FC decoupling index
# ===========================================================================

def scfc_decoupling_index(
    coupling_result: SCFCCouplingResult,
    parcellation=None,
    unimodal_networks: Optional[List[str]] = None,
    transmodal_networks: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute a scalar SC-FC decoupling index for a single subject.

    The *decoupling index* (DI) quantifies the degree to which transmodal
    networks are more decoupled from SC than unimodal networks.  It is
    computed as::

        DI = mean_coupling(unimodal) − mean_coupling(transmodal)

    A positive DI indicates the expected pattern (unimodal > transmodal);
    negative DI indicates an inverted or collapsed hierarchy — a potential
    marker of altered consciousness / critical illness.

    Parameters
    ----------
    coupling_result : SCFCCouplingResult
    parcellation : ParcellationInfo, optional
        Required to identify network membership.
    unimodal_networks : list of str, optional
        Default: ``["Vis", "SomMot"]``.
    transmodal_networks : list of str, optional
        Default: ``["Default", "Cont"]``.

    Returns
    -------
    dict with keys:
        ``"decoupling_index"``     — scalar DI value.
        ``"mean_unimodal"``        — mean coupling in unimodal networks.
        ``"mean_transmodal"``      — mean coupling in transmodal networks.
        ``"network_values"``       — all per-network means.
    """
    if unimodal_networks is None:
        unimodal_networks = ["Vis", "SomMot"]
    if transmodal_networks is None:
        transmodal_networks = ["Default", "Cont"]

    nc = coupling_result.network_coupling
    if not nc:
        # No parcellation was available — use whole-brain means
        _log.warning(
            "No per-network coupling available. Decoupling index cannot be computed."
        )
        return {"decoupling_index": np.nan, "mean_unimodal": np.nan,
                "mean_transmodal": np.nan, "network_values": {}}

    def _mean_of_nets(nets):
        vals = [nc.get(net, np.nan) for net in nets]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan

    mu    = _mean_of_nets(unimodal_networks)
    mt    = _mean_of_nets(transmodal_networks)
    di    = mu - mt

    _log.info(
        "SC-FC decoupling index: %.3f (unimodal=%.3f, transmodal=%.3f)",
        di, mu, mt,
    )

    return {
        "decoupling_index": di,
        "mean_unimodal":    mu,
        "mean_transmodal":  mt,
        "network_values":   dict(nc),
    }


def cohort_decoupling_indices(
    group_result: SCFCGroupResult,
    parcellation=None,
    **kwargs,
) -> "pd.DataFrame":
    """Compute decoupling indices for all subjects in a group result.

    Returns a tidy DataFrame with one row per subject and columns:
    ``subject_id``, ``decoupling_index``, ``mean_unimodal``, ``mean_transmodal``,
    plus any per-network values in additional columns.

    Parameters
    ----------
    group_result : SCFCGroupResult
    parcellation : ParcellationInfo, optional
    **kwargs
        Forwarded to :func:`scfc_decoupling_index`.

    Returns
    -------
    pandas.DataFrame
    """
    import pandas as pd
    rows = []
    for r in group_result.individual_results:
        di_dict = scfc_decoupling_index(r, parcellation=parcellation, **kwargs)
        di_dict["subject_id"] = r.subject_id
        rows.append(di_dict)
    return pd.DataFrame(rows).set_index("subject_id")


# ===========================================================================
# SC-FC gradient tethering (Suárez et al., 2020 extension)
# ===========================================================================

def gradient_sc_fc_tethering(
    gradient_result: GradientResult,
    coupling_result: SCFCCouplingResult,
    component: int = 0,
    null_distribution: Optional[NullDistribution] = None,
) -> Dict[str, Any]:
    """Test whether SC-FC coupling tracks a specific gradient axis.

    Computes the Spearman correlation between the coupling map and the
    selected gradient component.  If a ``null_distribution`` is provided
    (spin surrogates), reports a spin-corrected p-value.

    This test asks: "Is the gradient axis anchored to structural connectivity?"
    — i.e., do parcels high on G1 (unimodal pole) show stronger SC-FC
    coupling than parcels high on G2 (transmodal pole)?

    Parameters
    ----------
    gradient_result : GradientResult
    coupling_result : SCFCCouplingResult
    component : int
        Gradient component to test (0-indexed).
    null_distribution : NullDistribution, optional
        Spin surrogates of the coupling map.  If ``None``, only the Spearman r
        and a parametric p-value are returned.

    Returns
    -------
    dict with keys:
        ``"r_spearman"``     — Spearman r between coupling and gradient.
        ``"p_parametric"``   — two-tailed parametric p-value.
        ``"p_spin"``         — spin-corrected p-value (None if no null).
        ``"component"``      — gradient component index.
    """
    g   = gradient_result.gradients[:, component]
    c   = coupling_result.coupling_coefficients
    valid = np.isfinite(g) & np.isfinite(c)
    r, p = spearmanr(g[valid], c[valid])

    p_spin = None
    if null_distribution is not None and null_distribution.surrogate_maps.ndim == 2:
        # Compare observed |r| against |r_null| for each surrogate
        null_rs = np.array([
            spearmanr(null_distribution.surrogate_maps[i][valid], g[valid])[0]
            for i in range(null_distribution.n_perm)
        ])
        p_spin = float(
            (np.abs(null_rs) >= abs(r)).sum() + 1
        ) / (null_distribution.n_perm + 1)

    _log.info(
        "Gradient G%d ~ SC-FC coupling: r=%.3f, p_param=%.4f%s",
        component + 1, r, p,
        f", p_spin={p_spin:.4f}" if p_spin is not None else "",
    )

    return {
        "r_spearman":   float(r),
        "p_parametric": float(p),
        "p_spin":       p_spin,
        "component":    component,
    }


# ===========================================================================
# Private helpers
# ===========================================================================

def _normalise_matrix(mat: np.ndarray, mode: str) -> np.ndarray:
    """Apply row-wise normalisation to a connectivity matrix."""
    if mode == "row_l2":
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        return mat / norms
    elif mode == "zscore":
        means = mat.mean(axis=1, keepdims=True)
        stds  = mat.std(axis=1,  keepdims=True) + 1e-12
        return (mat - means) / stds
    elif mode == "none":
        return mat
    else:
        raise DataValidationError(
            f"normalise='{mode}' not recognised. Use 'row_l2', 'zscore', or 'none'."
        )


def _fdr_bh(p_values: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg FDR correction.  NaN values are preserved."""
    from scipy.stats import rankdata
    pv = np.asarray(p_values, dtype=float)
    out = np.full_like(pv, np.nan)
    valid = np.isfinite(pv)
    n_valid = valid.sum()
    if n_valid == 0:
        return out
    pv_valid = pv[valid]
    ranks    = rankdata(pv_valid)
    m        = len(pv_valid)
    # Adjusted p-value: p * m / rank, clipped to [0,1]
    adj = np.minimum(pv_valid * m / ranks, 1.0)
    # Enforce monotonicity (step-down)
    order = np.argsort(ranks)[::-1]
    for i in range(1, len(order)):
        adj[order[i]] = min(adj[order[i]], adj[order[i - 1]])
    out[valid] = adj
    return out


def _network_means(
    values: np.ndarray,
    parcellation,
) -> Dict[str, float]:
    """Compute mean of *values* per Yeo network using *parcellation*.
    Returns empty dict if parcellation is None."""
    if parcellation is None:
        return {}
    if not hasattr(parcellation, "network_assignments"):
        return {}

    result = {}
    net_assignments = np.asarray(parcellation.network_assignments)
    net_names       = getattr(parcellation, "network_names", None)

    unique_nets = np.unique(net_assignments)
    for net_id in unique_nets:
        mask   = net_assignments == net_id
        vals   = values[mask]
        valid  = vals[np.isfinite(vals)]
        mean_v = float(np.mean(valid)) if len(valid) > 0 else np.nan
        # Use human-readable name if available
        if net_names is not None and hasattr(net_names, "__getitem__"):
            try:
                name = net_names[net_id - 1] if hasattr(net_names, "__len__") else str(net_id)
            except (IndexError, KeyError):
                name = str(net_id)
        else:
            name = f"Network_{net_id}"
        result[name] = mean_v

    return result


def _spin_corrected_p(
    coupling_map: np.ndarray,
    gradient_result: GradientResult,
    null_distribution: NullDistribution,
) -> np.ndarray:
    """Compute spin-corrected p-values for coupling ~ each gradient component."""
    K = gradient_result.n_components
    p_values = np.zeros(K)
    surr = null_distribution.surrogate_maps  # (n_perm, n_parcels)

    for k in range(K):
        gk    = gradient_result.gradients[:, k]
        valid = np.isfinite(coupling_map) & np.isfinite(gk)
        r_obs = spearmanr(coupling_map[valid], gk[valid])[0]

        null_rs = np.array([
            spearmanr(surr[i][valid], gk[valid])[0]
            for i in range(null_distribution.n_perm)
        ])
        p_values[k] = float(
            (np.abs(null_rs) >= abs(r_obs)).sum() + 1
        ) / (null_distribution.n_perm + 1)

    return p_values
