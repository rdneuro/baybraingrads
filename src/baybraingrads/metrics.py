"""
baybraingrads.metrics
=====================
Gradient summary metrics that capture cortical hierarchy organisation.

Three primary metric families are implemented here, following the literature
consensus (Bethlehem et al., 2020; Park et al., 2021):

Eccentricity (Park et al., 2021, eLife 10:e64694)
    The Euclidean distance of each parcel from the gradient-space centroid
    (origin of the aligned space).  High eccentricity = extreme specialisation
    (primary sensory/motor or default-mode extremes).  Low eccentricity =
    integrative, intermediate position.  Eccentricity correlates positively
    with within-module degree z-score and negatively with participation
    coefficient.

Within-network dispersion (Bethlehem et al., 2020, NeuroImage 222:117299)
    Mean Euclidean distance of each parcel within a Yeo network from that
    network's centroid in gradient space.  Reflects internal heterogeneity
    of the network.  A compressed DMN (low dispersion) indicates
    de-differentiation of the transmodal end of the hierarchy.

Between-network dispersion
    Euclidean distance between network centroids.  Reflects how well the
    networks are separated in gradient space (functional differentiation).

Gradient range
    Global max − min per gradient component.  A reduction in gradient range
    in patients indicates a collapse of the unimodal-to-transmodal hierarchy —
    a hallmark finding in neurological disorders.

All functions accept a :class:`~baybraingrads.utils.GradientResult` and a
:class:`~baybraingrads.parcellation.ParcellationInfo` and return a typed
:class:`~baybraingrads.utils.GradientMetrics` object.

References
----------
Park et al. (2021) eLife 10:e64694
Bethlehem et al. (2020) NeuroImage 222:117299
Margulies et al. (2016) PNAS 113:12574-12579
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from baybraingrads.utils import (
    DataValidationError,
    GradientMetrics,
    GradientResult,
    cohens_d,
    get_logger,
)

_log = get_logger(__name__)


# ===========================================================================
# Primary entry point
# ===========================================================================

def network_metrics(
    result: GradientResult,
    parcellation,                      # ParcellationInfo
    n_gradient_dims: Optional[int] = None,
) -> GradientMetrics:
    """Compute all standard gradient summary metrics for a
    :class:`~baybraingrads.utils.GradientResult`.

    This function is the main entry point for downstream statistical analysis
    (Bayesian models, clinical correlations, ML features).

    Parameters
    ----------
    result : GradientResult
        Gradient scores (n_parcels, K).
    parcellation : ParcellationInfo
        Schaefer parcellation metadata providing network assignments.
    n_gradient_dims : int, optional
        Number of gradient dimensions to use for metric computation.  Defaults
        to ``result.n_components``.  Set to 2 to compute eccentricity only in
        the G1–G2 plane (common in the literature).

    Returns
    -------
    GradientMetrics
        All summary metrics in a single typed container.

    Examples
    --------
    >>> metrics = bbg.metrics.network_metrics(grad_result, parc)
    >>> print(metrics.summary_table())
    >>> print(metrics.eccentricity[:5])
    """
    K   = n_gradient_dims or result.n_components
    G   = result.gradients[:, :K]       # (n_parcels, K)
    P   = result.n_parcels
    nets = parcellation.unique_networks

    # ---- Eccentricity ----
    # Distance from the global centroid of the gradient space.
    # The centroid is the mean gradient position across all parcels.
    centroid    = G.mean(axis=0)              # (K,)
    eccentricity = np.linalg.norm(G - centroid, axis=1)  # (P,)

    # ---- Network centroids ----
    centroids: Dict[str, np.ndarray] = {}
    for net in nets:
        idx = parcellation.network_indices(net)
        centroids[net] = G[idx].mean(axis=0)  # (K,)

    # ---- Within-network dispersion ----
    within_disp: Dict[str, float] = {}
    for net in nets:
        idx    = parcellation.network_indices(net)
        g_net  = G[idx]                              # (n_net, K)
        diffs  = g_net - centroids[net]              # (n_net, K)
        within_disp[net] = float(np.linalg.norm(diffs, axis=1).mean())

    # ---- Between-network dispersion ----
    n_nets = len(nets)
    bw_disp = np.zeros((n_nets, n_nets))
    for i, net_i in enumerate(nets):
        for j, net_j in enumerate(nets):
            bw_disp[i, j] = np.linalg.norm(centroids[net_i] - centroids[net_j])

    # ---- Gradient range ----
    g_range = G.max(axis=0) - G.min(axis=0)  # (K,)

    _log.info(
        "Gradient metrics computed: eccentricity range [%.3f, %.3f], "
        "G1 range=%.3f",
        eccentricity.min(), eccentricity.max(), g_range[0],
    )

    return GradientMetrics(
        eccentricity               = eccentricity,
        within_network_dispersion  = within_disp,
        between_network_dispersion = bw_disp,
        network_centroids          = centroids,
        gradient_range             = g_range,
        network_labels             = nets,
    )


# ===========================================================================
# Per-subject or cohort-level metrics from a list of GradientResults
# ===========================================================================

def cohort_metrics_dataframe(
    results: List[GradientResult],
    parcellation,
    subject_ids: Optional[List[str]] = None,
    n_gradient_dims: Optional[int] = None,
) -> "pd.DataFrame":
    """Compute gradient metrics for a cohort and return a tidy DataFrame.

    Each row is one subject.  Columns include per-network dispersion, mean
    eccentricity, and gradient range for each component — exactly the feature
    set needed as inputs to the Bayesian models and ML classifier in Chat 2.

    Parameters
    ----------
    results : list of GradientResult
    parcellation : ParcellationInfo
    subject_ids : list of str, optional
        If not given, taken from ``result.subject_id``.
    n_gradient_dims : int, optional

    Returns
    -------
    pd.DataFrame
        One row per subject with flattened metric columns.

    Examples
    --------
    >>> df = bbg.metrics.cohort_metrics_dataframe(indiv_results, parc)
    >>> df.to_csv("gradient_metrics_cohort.csv")
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required: pip install pandas") from e

    rows = []
    for i, res in enumerate(results):
        m   = network_metrics(res, parcellation, n_gradient_dims)
        sid = (subject_ids[i] if subject_ids else None) or res.subject_id or f"sub-{i+1:02d}"
        row: dict = {"subject_id": sid}

        # Per-network within-dispersion
        for net, val in m.within_network_dispersion.items():
            row[f"disp_within_{net}"] = val

        # Mean eccentricity overall and per network
        row["eccentricity_global_mean"] = float(m.eccentricity.mean())
        row["eccentricity_global_std"]  = float(m.eccentricity.std())
        for net in m.network_labels:
            idx = parcellation.network_indices(net)
            row[f"eccentricity_{net}_mean"] = float(m.eccentricity[idx].mean())

        # Gradient range per component
        for k, r in enumerate(m.gradient_range):
            row[f"G{k+1}_range"] = float(r)

        # Network centroid G1 position (most informative single metric)
        for net in m.network_labels:
            row[f"G1_centroid_{net}"] = float(m.network_centroids[net][0])

        rows.append(row)

    return pd.DataFrame(rows).set_index("subject_id")


# ===========================================================================
# Gradient-severity correlations (no control group needed)
# ===========================================================================

def gradient_clinical_correlation(
    results: List[GradientResult],
    clinical_values: np.ndarray,
    parcellation,
    gradient_component: int = 0,
    metric: str = "eccentricity",
    method: str = "spearman",
    n_gradient_dims: Optional[int] = None,
) -> Dict:
    """Correlate a gradient metric with a continuous clinical variable across
    the cohort.

    This within-group analysis requires no control group and directly tests
    the hypothesis that gradient disruption scales with illness severity.
    For the COVID-19 ICU study, clinical variables of interest include:
    APACHE-II score, ICU length of stay, ventilator days, MoCA score.

    Parameters
    ----------
    results : list of GradientResult
        One per patient.
    clinical_values : np.ndarray, shape (n_subjects,)
        Clinical variable values in the same order as *results*.
    parcellation : ParcellationInfo
    gradient_component : int
        Index of the gradient component (0-based; 0 = G1).
    metric : str
        ``"eccentricity"``, ``"dispersion_within_{network}"``,
        ``"G{k}_range"``, or ``"G1_centroid_{network}"``.
    method : str
        ``"spearman"`` (default, robust to outliers) or ``"pearson"``.
    n_gradient_dims : int, optional

    Returns
    -------
    dict with keys:
        ``"r"``       — correlation coefficient per parcel (if eccentricity)
                        or scalar (if summary metric).
        ``"p_value"`` — uncorrected p-value (spatial correction via
                        null_models.spin_test is the next step).
        ``"n"``       — sample size.

    Notes
    -----
    Use :func:`~baybraingrads.null_models.spin_test` to apply spatial-
    autocorrelation-corrected p-values on the per-parcel correlation map.
    Uncorrected p-values are provided here for reference only.
    """
    if len(results) != len(clinical_values):
        raise DataValidationError(
            f"len(results)={len(results)} ≠ len(clinical_values)={len(clinical_values)}"
        )
    n = len(results)
    clin = np.asarray(clinical_values, dtype=float)

    if "eccentricity" in metric:
        # Per-parcel correlation map
        parcel_vals = np.zeros((n, results[0].n_parcels))
        for i, res in enumerate(results):
            m = network_metrics(res, parcellation, n_gradient_dims)
            parcel_vals[i] = m.eccentricity

        r_map = np.zeros(results[0].n_parcels)
        p_map = np.zeros(results[0].n_parcels)
        corr_fn = stats.spearmanr if method == "spearman" else stats.pearsonr
        for j in range(results[0].n_parcels):
            r, p = corr_fn(parcel_vals[:, j], clin)
            r_map[j] = r
            p_map[j] = p

        _log.info(
            "Parcel-level %s correlation with clinical variable: "
            "max |r|=%.3f at parcel %d",
            metric, np.abs(r_map).max(), np.abs(r_map).argmax(),
        )
        return {"r": r_map, "p_value": p_map, "n": n, "metric": metric, "method": method}

    else:
        # Summary-level scalar correlation
        df = cohort_metrics_dataframe(results, parcellation, n_gradient_dims=n_gradient_dims)
        if metric not in df.columns:
            raise DataValidationError(
                f"Metric '{metric}' not found. Available: {list(df.columns)}"
            )
        values = df[metric].values
        corr_fn = stats.spearmanr if method == "spearman" else stats.pearsonr
        r, p = corr_fn(values, clin)
        _log.info(
            "Scalar %s vs clinical: %s r=%.3f, p=%.4f", metric, method, r, p
        )
        return {"r": float(r), "p_value": float(p), "n": n, "metric": metric}


# ===========================================================================
# Effect size: between-group gradient comparisons (with external controls)
# ===========================================================================

def gradient_group_comparison(
    results_group1: List[GradientResult],
    results_group2: List[GradientResult],
    parcellation,
    gradient_component: int = 0,
    n_gradient_dims: Optional[int] = None,
    label1: str = "Group1",
    label2: str = "Group2",
) -> "pd.DataFrame":
    """Compare gradient eccentricity between two groups parcel-by-parcel.

    Returns uncorrected t-test p-values and Cohen's d effect sizes.
    Apply :func:`~baybraingrads.null_models.spin_test` for spatial correction.

    Parameters
    ----------
    results_group1, results_group2 : list of GradientResult
    parcellation : ParcellationInfo
    gradient_component : int
        Which gradient component to compare.
    n_gradient_dims : int, optional
    label1, label2 : str
        Group labels for column naming.

    Returns
    -------
    pd.DataFrame, shape (n_parcels, 5)
        Columns: parcel_name, mean_group1, mean_group2, cohens_d, p_uncorrected.
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required: pip install pandas") from e

    def _get_eccentricity(res_list):
        arr = np.zeros((len(res_list), res_list[0].n_parcels))
        for i, r in enumerate(res_list):
            m = network_metrics(r, parcellation, n_gradient_dims)
            arr[i] = m.eccentricity
        return arr

    e1 = _get_eccentricity(results_group1)  # (n1, P)
    e2 = _get_eccentricity(results_group2)  # (n2, P)
    P  = e1.shape[1]

    rows = []
    for j in range(P):
        t_stat, p = stats.ttest_ind(e1[:, j], e2[:, j])
        d = cohens_d(e1[:, j], e2[:, j])
        rows.append({
            "parcel":             parcellation.parcel_names[j] if j < len(parcellation.parcel_names) else f"parcel_{j}",
            f"mean_{label1}":     float(e1[:, j].mean()),
            f"mean_{label2}":     float(e2[:, j].mean()),
            "cohens_d":           float(d),
            "p_uncorrected":      float(p),
        })
    df = pd.DataFrame(rows)
    df["significant_fdr"] = _fdr_correction(df["p_uncorrected"].values)
    _log.info(
        "Group comparison: %d/%d parcels significant (FDR q<0.05)",
        df["significant_fdr"].sum(), P,
    )
    return df


# ===========================================================================
# Gradient hierarchy index
# ===========================================================================

def hierarchy_index(
    result: GradientResult,
    parcellation,
) -> float:
    """Compute a single scalar summary of the cortical hierarchy strength.

    The hierarchy index is the Spearman correlation between the G1 parcel
    scores and the expected unimodal-to-transmodal rank order (Vis=1 → DMN=7).

    A value near +1.0 indicates an intact cortical hierarchy; values
    approaching 0 indicate hierarchy collapse (a key finding in delirium and
    disorders of consciousness).

    Parameters
    ----------
    result : GradientResult
    parcellation : ParcellationInfo

    Returns
    -------
    float
        Spearman ρ between G1 scores and expected network rank.

    Notes
    -----
    This is a whole-brain scalar, so no spatial null model is needed — a
    standard permutation test (shuffling the G1 scores) suffices.
    """
    from baybraingrads.parcellation import GRADIENT_ORDER

    network_rank = {net: rank + 1 for rank, net in enumerate(GRADIENT_ORDER)}
    parcel_rank = np.array(
        [network_rank.get(parcellation.parcel_to_network(j), 0)
         for j in range(result.n_parcels)]
    )
    g1 = result.gradients[:, 0]
    mask = parcel_rank > 0
    rho, p = stats.spearmanr(g1[mask], parcel_rank[mask])
    _log.info("Hierarchy index ρ = %.3f (p = %.4f)", rho, p)
    return float(rho)


def cohort_hierarchy_indices(
    results: List[GradientResult],
    parcellation,
) -> np.ndarray:
    """Compute the hierarchy index for every subject in a cohort.

    Parameters
    ----------
    results : list of GradientResult
    parcellation : ParcellationInfo

    Returns
    -------
    np.ndarray, shape (n_subjects,)
        Per-subject hierarchy indices.
    """
    return np.array([hierarchy_index(r, parcellation) for r in results])


# ===========================================================================
# Helpers
# ===========================================================================

def _fdr_correction(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR correction.  Returns boolean mask of discoveries."""
    n  = len(p_values)
    ranked = np.argsort(p_values)
    thresholds = (np.arange(1, n + 1) / n) * alpha
    significant = np.zeros(n, dtype=bool)
    max_sig = -1
    for k, idx in enumerate(ranked):
        if p_values[idx] <= thresholds[k]:
            max_sig = k
    if max_sig >= 0:
        significant[ranked[:max_sig + 1]] = True
    return significant
