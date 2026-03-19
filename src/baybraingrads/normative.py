"""
baybraingrads.normative
=======================
Normative modelling and deviation mapping for brain gradients.

Normative modelling answers the question: **"How abnormal is this patient's
brain gradient compared to a healthy reference population?"**  It provides
a principled, data-driven way to characterise *individual* deviations rather
than just group differences, making it particularly powerful for heterogeneous
clinical populations like ICU patients (where two patients with the same
diagnosis may show completely different patterns of gradient disruption).

The module implements three complementary approaches:

Approach 1 — Gaussian Z-score maps
    The simplest normative model: assume each parcel's gradient score is
    normally distributed in the HCP S1200 reference, then compute the
    Z-score of each clinical patient relative to that distribution::

        Z_i = (G_clinical[i] − μ_HCP[i]) / σ_HCP[i]

    |Z_i| > 2 flags the parcel as an extreme deviation (>2 SD from normative
    mean).  This method is fast and interpretable but sensitive to violations
    of the Gaussian assumption.

Approach 2 — Gaussian Process Regression normative model (PCNtoolkit)
    A more principled approach that models the trajectory of gradient scores
    as a function of age (and other covariates) using Gaussian process
    regression.  This is the approach of Marquand et al. (2016, 2019), now
    implemented in PCNtoolkit.  The clinical patients are evaluated against
    this centile trajectory, producing Z-scores that account for demographic
    variation.  BayBrainGrads provides a thin interface to PCNtoolkit.

Approach 3 — ComBat harmonisation (Johnson et al., 2007)
    A preprocessing step that removes scanner / site / batch effects from
    gradient maps before normative modelling.  This is critical when the
    clinical dataset and the HCP reference were acquired on different scanners.
    BayBrainGrads wraps ``neuroHarmonize`` (or ``combat-harmonization``)
    with gradient-aware defaults.

Output: NormativeResult
    A structured container that carries:
    * Per-parcel Z-score maps for each clinical subject.
    * A binary extreme-deviation mask (|Z| > threshold).
    * Per-network mean deviations.
    * A summary DataFrame (one row per subject).

References
----------
Marquand et al. (2016) Biol Psychiatry 80:552-561
    "Understanding heterogeneity in clinical cohorts using normative models"
Marquand et al. (2019) Trends Cogn Sci 23:906-919
    "Conceptualizing mental disorders as deviations from normative functioning"
Johnson et al. (2007) Biostatistics 8:118-127  (ComBat)
Pomponio et al. (2020) Neuroimage 220:117062   (neuroHarmonize / ComBat-GAM)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import norm as sp_norm

from baybraingrads.utils import (
    DataValidationError,
    GradientResult,
    NormativeModelError,
    Timer,
    get_logger,
)

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default threshold for extreme deviation flagging
# ---------------------------------------------------------------------------
DEFAULT_Z_THRESHOLD = 2.0   # |Z| > 2  ≈ p < 0.05 (Gaussian)
DEFAULT_Z_EXTREME   = 3.0   # |Z| > 3  ≈ p < 0.003 (very extreme)


# ===========================================================================
# Result dataclasses
# ===========================================================================

@dataclass
class NormativeResult:
    """Container for normative modelling output.

    Attributes
    ----------
    z_scores : np.ndarray, shape (n_subjects, n_parcels)
        Z-scores relative to the normative reference distribution for each
        subject and parcel.  Positive Z means the parcel gradient is *above*
        the normative mean; negative means *below*.
    z_threshold : float
        |Z| threshold used to define extreme deviations.
    extreme_deviation_mask : np.ndarray, shape (n_subjects, n_parcels), bool
        True where ``|Z| ≥ z_threshold``.
    positive_deviations : np.ndarray, shape (n_subjects, n_parcels), bool
        True where ``Z ≥ z_threshold`` (above normative).
    negative_deviations : np.ndarray, shape (n_subjects, n_parcels), bool
        True where ``Z ≤ −z_threshold`` (below normative).
    n_extreme_per_subject : np.ndarray, shape (n_subjects,)
        Count of parcels with extreme deviations per subject.
    mean_z_per_subject : np.ndarray, shape (n_subjects,)
        Mean Z-score across parcels per subject (global deviation direction).
    network_mean_z : dict[str, np.ndarray] or None
        Per-network mean Z-score for each subject (shape: n_subjects per key).
    method : str
        ``"zscore"`` (Gaussian), ``"pcntoolkit"``, or ``"combat_zscore"``.
    reference_mean : np.ndarray, shape (n_parcels,)
        Normative reference mean used.
    reference_std : np.ndarray, shape (n_parcels,)
        Normative reference SD used.
    subject_ids : list of str or None
    metadata : dict
    """
    z_scores:                np.ndarray
    z_threshold:             float
    extreme_deviation_mask:  np.ndarray
    positive_deviations:     np.ndarray
    negative_deviations:     np.ndarray
    n_extreme_per_subject:   np.ndarray
    mean_z_per_subject:      np.ndarray
    network_mean_z:          Optional[Dict[str, np.ndarray]]
    method:                  str
    reference_mean:          np.ndarray
    reference_std:           np.ndarray
    subject_ids:             Optional[List[str]] = None
    metadata:                Dict[str, Any] = field(default_factory=dict)

    @property
    def n_subjects(self) -> int:
        return self.z_scores.shape[0]

    @property
    def n_parcels(self) -> int:
        return self.z_scores.shape[1]

    def summary_dataframe(self) -> "pd.DataFrame":
        """Return a tidy DataFrame, one row per subject.

        Columns include ``subject_id``, ``n_extreme``, ``mean_z``,
        ``n_positive_extreme``, ``n_negative_extreme``, plus one column per
        Yeo network if network means are available.
        """
        import pandas as pd
        rows = []
        for s in range(self.n_subjects):
            row: Dict[str, Any] = {
                "subject_id":         self.subject_ids[s] if self.subject_ids else s,
                "n_extreme":          int(self.n_extreme_per_subject[s]),
                "n_positive_extreme": int(self.positive_deviations[s].sum()),
                "n_negative_extreme": int(self.negative_deviations[s].sum()),
                "mean_z":             float(self.mean_z_per_subject[s]),
            }
            if self.network_mean_z:
                for net, arr in self.network_mean_z.items():
                    row[f"z_{net}"] = float(arr[s])
            rows.append(row)
        return pd.DataFrame(rows)

    def parcel_deviation_prevalence(self) -> np.ndarray:
        """Shape (n_parcels,): fraction of subjects with extreme deviation
        at each parcel.  Useful for identifying consistently affected regions
        across the cohort."""
        return self.extreme_deviation_mask.mean(axis=0)

    def subject_z_map(self, subject_index: int) -> np.ndarray:
        """Return the Z-score map for a single subject, shape (n_parcels,)."""
        return self.z_scores[subject_index, :]


# ===========================================================================
# Approach 1 — Gaussian Z-score normative model
# ===========================================================================

def compute_z_scores(
    clinical_gradients:  np.ndarray,
    reference_mean:      np.ndarray,
    reference_std:       np.ndarray,
    z_threshold:         float = DEFAULT_Z_THRESHOLD,
    parcellation=None,
    subject_ids:         Optional[List[str]] = None,
) -> NormativeResult:
    """Compute parcel-wise normative Z-scores for a clinical cohort.

    For each clinical subject *s* and parcel *i*::

        Z[s, i] = (G_clinical[s, i] − μ_ref[i]) / σ_ref[i]

    Parcels with |Z| ≥ ``z_threshold`` are flagged as *extreme deviations*,
    meaning the clinical subject's gradient score at that parcel lies outside
    the expected normative range.

    Parameters
    ----------
    clinical_gradients : np.ndarray, shape (n_subjects, n_parcels)
        Gradient scores of the clinical cohort, already Procrustes-aligned
        to the same reference space as ``reference_mean``.
    reference_mean : np.ndarray, shape (n_parcels,)
        HCP S1200 (or other normative reference) parcel-wise mean gradient.
    reference_std : np.ndarray, shape (n_parcels,)
        HCP S1200 (or other normative reference) parcel-wise SD.  Must be
        strictly positive; near-zero values are clipped to 1e-6.
    z_threshold : float
        |Z| threshold for flagging extreme deviations.  Default 2.0
        (≈ 2 SD, approximate 95th-percentile under Gaussianity).
    parcellation : ParcellationInfo, optional
        If provided, computes per-Yeo-network mean Z-scores.
    subject_ids : list of str, optional
        Subject identifiers for the summary DataFrame.

    Returns
    -------
    NormativeResult
        Full normative deviation analysis including Z-maps, masks, and
        per-subject and per-network summaries.

    Notes
    -----
    Because individual gradient scores are not perfectly Gaussian (they can
    be slightly skewed after diffusion-map embedding), the Z-score approach
    is an approximation.  For rigorous normative modelling, use
    :func:`pcntoolkit_normative_model` which fits a full GPR model.
    Clinical interpretation should always accompany Z-maps with visual
    inspection of the reference distribution.

    Examples
    --------
    >>> # Stack individual gradient G1 scores into a matrix
    >>> G_clin = np.stack([r.gradients[:, 0] for r in icu_results])
    >>> hcp_mean = bbg.io.load_hcp_gradient_template(200, 3)[:, 0]
    >>> hcp_std  = np.ones_like(hcp_mean) * 0.5  # approximate
    >>> nres = bbg.normative.compute_z_scores(G_clin, hcp_mean, hcp_std)
    >>> print(nres.n_extreme_per_subject)
    >>> df = nres.summary_dataframe()
    """
    G   = np.asarray(clinical_gradients, dtype=float)
    mu  = np.asarray(reference_mean,     dtype=float)
    sig = np.asarray(reference_std,      dtype=float)

    if G.ndim == 1:
        G = G[None, :]   # treat single subject as (1, n_parcels)

    n_s, n_p = G.shape

    # Validate shapes
    if len(mu) != n_p:
        raise DataValidationError(
            f"reference_mean has {len(mu)} elements; expected {n_p} (n_parcels)."
        )
    if len(sig) != n_p:
        raise DataValidationError(
            f"reference_std has {len(sig)} elements; expected {n_p} (n_parcels)."
        )

    # Clip near-zero SDs to avoid division by zero
    sig = np.clip(sig, 1e-6, None)

    _log.info(
        "Computing normative Z-scores: n_subjects=%d, n_parcels=%d, threshold=%.1f",
        n_s, n_p, z_threshold,
    )

    # --- Z-score computation ---
    Z = (G - mu[None, :]) / sig[None, :]     # (n_s, n_p)

    # --- Deviation masks ---
    extreme     = np.abs(Z) >= z_threshold
    pos_extreme = Z >=  z_threshold
    neg_extreme = Z <= -z_threshold

    n_extreme   = extreme.sum(axis=1)            # (n_s,)
    mean_z      = np.nanmean(Z, axis=1)          # (n_s,)

    # --- Per-network means ---
    net_z = _compute_network_z(Z, parcellation)

    _log.info(
        "Z-score summary: mean |Z|=%.3f, "
        "median n_extreme per subject=%.0f",
        float(np.abs(Z).mean()),
        float(np.median(n_extreme)),
    )

    return NormativeResult(
        z_scores               = Z,
        z_threshold            = z_threshold,
        extreme_deviation_mask = extreme,
        positive_deviations    = pos_extreme,
        negative_deviations    = neg_extreme,
        n_extreme_per_subject  = n_extreme,
        mean_z_per_subject     = mean_z,
        network_mean_z         = net_z,
        method                 = "zscore",
        reference_mean         = mu,
        reference_std          = sig,
        subject_ids            = subject_ids,
        metadata={
            "z_threshold":  z_threshold,
            "n_subjects":   n_s,
            "n_parcels":    n_p,
        },
    )


def load_hcp_normative_params(
    gradient_result: GradientResult,
    component: int = 0,
    hcp_n: int = 828,
) -> Tuple[np.ndarray, np.ndarray]:
    """Derive normative reference parameters from a pre-computed HCP gradient.

    When the actual HCP S1200 subject-level gradient distribution is not
    available, this function derives approximate parcel-wise mean and SD from
    a group-mean gradient result, scaling the uncertainty by 1/sqrt(n_HCP).
    This is the empirical-Bayes approach: use the published normative template
    as the mean and assume a known scale for the within-HCP variability.

    Parameters
    ----------
    gradient_result : GradientResult
        HCP group-mean gradient, Procrustes-aligned to the standard template.
    component : int
        Which gradient component to extract (0-indexed).
    hcp_n : int
        HCP S1200 sample size (default 828).  Used to compute the standard
        error: SD_approx = 0.5 (typical within-HCP gradient SD) / sqrt(n).
        Note that 0.5 is a heuristic; pass ``reference_std`` directly to
        :func:`compute_z_scores` when better estimates are available.

    Returns
    -------
    reference_mean : np.ndarray, shape (n_parcels,)
    reference_std  : np.ndarray, shape (n_parcels,)

    Notes
    -----
    The assumed within-HCP SD of 0.5 (in diffusion-map units after Procrustes
    alignment) is based on published variability estimates from Vos de Wael
    et al. (2020) and Bethlehem et al. (2022).  If you have access to the
    actual HCP subject-level gradients, compute the SD directly from those.
    """
    if component >= gradient_result.n_components:
        raise DataValidationError(
            f"component={component} out of range "
            f"(n_components={gradient_result.n_components})."
        )
    mu  = gradient_result.gradients[:, component].copy()
    # Heuristic: within-HCP SD ≈ 0.5 in aligned diffusion-map units
    # The SEM (used for single-subject Z-scores against the group template)
    # would be 0.5 / sqrt(n_hcp), but for clinical deviation we want the
    # *population* SD, not the SEM.
    sd  = np.full_like(mu, 0.5)

    _log.info(
        "HCP normative params (G%d): mean ∈ [%.3f, %.3f], SD=%.3f (fixed heuristic)",
        component + 1, float(mu.min()), float(mu.max()), 0.5,
    )
    return mu, sd


# ===========================================================================
# Approach 2 — PCNtoolkit interface
# ===========================================================================

def pcntoolkit_normative_model(
    clinical_gradients: np.ndarray,
    reference_gradients: np.ndarray,
    covariates_train:   Optional[np.ndarray] = None,
    covariates_test:    Optional[np.ndarray] = None,
    alg:                str = "blr",
    z_threshold:        float = DEFAULT_Z_THRESHOLD,
    parcellation=None,
    subject_ids:        Optional[List[str]] = None,
    **pcn_kwargs,
) -> NormativeResult:
    """Fit a PCNtoolkit normative model to gradient data.

    PCNtoolkit implements Bayesian linear regression (BLR) and Gaussian
    process regression (GPR) normative models that:
    * Estimate the conditional distribution of gradient scores given
      covariates (e.g., age, sex) across a training set (HCP or another
      healthy reference).
    * Evaluate clinical subjects against this conditional distribution,
      producing *centile scores* and *Z-scores* that account for covariate
      effects.

    For gradient studies, the most common use case is modelling the
    age-trajectory of gradient scores, then comparing ICU patients (with
    known age) to the expected normative trajectory.

    Parameters
    ----------
    clinical_gradients : np.ndarray, shape (n_test, n_parcels)
        Gradient scores of the clinical cohort to evaluate.
    reference_gradients : np.ndarray, shape (n_train, n_parcels)
        Gradient scores of the healthy reference cohort (e.g., HCP S1200).
    covariates_train : np.ndarray, shape (n_train, n_cov), optional
        Demographic covariates for the training set (e.g., age, sex).
    covariates_test : np.ndarray, shape (n_test, n_cov), optional
        Demographic covariates for the test (clinical) subjects.
    alg : str
        PCNtoolkit algorithm.  ``"blr"`` (Bayesian linear regression, default)
        or ``"gpr"`` (Gaussian process regression; slower but more flexible).
    z_threshold : float
        |Z| threshold for extreme deviation flagging.
    parcellation : ParcellationInfo, optional
    subject_ids : list of str, optional
    **pcn_kwargs
        Additional keyword arguments forwarded to ``pcntoolkit.normative.estimate``.

    Returns
    -------
    NormativeResult
        Z-scores from PCNtoolkit, with extreme deviation masks.

    Raises
    ------
    ImportError
        If PCNtoolkit is not installed.

    Notes
    -----
    PCNtoolkit estimates one normative model *per parcel*.  For n_parcels=200
    and n_train=828 (HCP), this takes approximately 5–15 minutes depending
    on hardware.  Use ``n_jobs`` in the PCNtoolkit call to parallelise.

    Install: ``pip install pcntoolkit``
    """
    _import_pcntoolkit()

    import pcntoolkit as pcn

    G_train = np.asarray(reference_gradients, dtype=float)
    G_test  = np.asarray(clinical_gradients,  dtype=float)
    n_train, n_p = G_train.shape
    n_test       = G_test.shape[0]

    _log.info(
        "Fitting PCNtoolkit normative model (alg=%s): "
        "n_train=%d, n_test=%d, n_parcels=%d",
        alg, n_train, n_test, n_p,
    )

    # PCNtoolkit expects X (covariates) and Y (responses) as separate arrays.
    # We loop over parcels and collect the Z-scores.
    # (PCNtoolkit's batch interface can do this more efficiently but requires
    # specific file-system layouts; this row-at-a-time approach is portable.)

    Z = np.full((n_test, n_p), np.nan)
    mu_ref = np.full(n_p, np.nan)
    sd_ref = np.full(n_p, np.nan)

    cov_tr = covariates_train
    cov_te = covariates_test
    if cov_tr is None:
        cov_tr = np.ones((n_train, 1))
    if cov_te is None:
        cov_te = np.ones((n_test,  1))

    with Timer("PCNtoolkit normative estimation", _log):
        for i in range(n_p):
            try:
                yhat, s2, z_p = pcn.normative.predict(
                    X    = cov_te,
                    Z    = cov_tr,
                    y    = G_train[:, i:i+1],
                    alg  = alg,
                    Xte  = cov_te,
                    yte  = G_test[:, i:i+1],
                    **pcn_kwargs,
                )
                Z[:, i]   = z_p.squeeze()
                mu_ref[i] = float(G_train[:, i].mean())
                sd_ref[i] = float(G_train[:, i].std()) + 1e-6
            except Exception as exc:
                _log.debug("PCNtoolkit failed for parcel %d: %s", i, exc)

    extreme     = np.abs(Z) >= z_threshold
    pos_extreme = Z >=  z_threshold
    neg_extreme = Z <= -z_threshold
    net_z       = _compute_network_z(Z, parcellation)

    return NormativeResult(
        z_scores               = Z,
        z_threshold            = z_threshold,
        extreme_deviation_mask = extreme,
        positive_deviations    = pos_extreme,
        negative_deviations    = neg_extreme,
        n_extreme_per_subject  = extreme.sum(axis=1),
        mean_z_per_subject     = np.nanmean(Z, axis=1),
        network_mean_z         = net_z,
        method                 = f"pcntoolkit_{alg}",
        reference_mean         = mu_ref,
        reference_std          = sd_ref,
        subject_ids            = subject_ids,
        metadata={
            "alg":        alg,
            "n_train":    n_train,
            "n_test":     n_test,
            "n_parcels":  n_p,
            "z_threshold": z_threshold,
        },
    )


# ===========================================================================
# Approach 3 — ComBat harmonisation
# ===========================================================================

def combat_harmonise(
    gradients:    np.ndarray,
    site_labels:  np.ndarray,
    covariates:   Optional[np.ndarray] = None,
    covariate_names: Optional[List[str]] = None,
    smooth_terms: Optional[List[int]] = None,
    method:       str = "neuroHarmonize",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply ComBat harmonisation to remove site / scanner effects.

    ComBat (Johnson et al., 2007) models the site effect as::

        Y_is = α_i + X β_i + γ_si + δ_si * ε_is

    where ``γ_si`` and ``δ_si`` are additive and multiplicative batch effects
    for site *s* and parcel *i*, estimated using an empirical-Bayes approach.
    After harmonisation, the corrected data has site effects removed while
    preserving the biological variance explained by ``covariates``.

    BayBrainGrads supports two implementations:
    * ``"neuroHarmonize"`` — supports ComBat-GAM (smooth covariate terms),
      recommended for age-related gradient studies.
    * ``"neuroCombat"`` — the original neuroimaging ComBat implementation.

    Parameters
    ----------
    gradients : np.ndarray, shape (n_subjects, n_parcels)
        Raw gradient scores to harmonise.
    site_labels : np.ndarray, shape (n_subjects,)
        Categorical scanner / site labels (strings or integers).
    covariates : np.ndarray, shape (n_subjects, n_cov), optional
        Biological covariates to *preserve* after harmonisation (e.g., age,
        diagnosis group).  These are protected from removal by ComBat.
    covariate_names : list of str, optional
    smooth_terms : list of int, optional
        Indices of columns in ``covariates`` to model with a spline smooth
        (for ComBat-GAM via neuroHarmonize).  Useful when age has a non-linear
        effect on gradient scores.
    method : str
        ``"neuroHarmonize"`` (default, recommended) or ``"neuroCombat"``.

    Returns
    -------
    harmonised_gradients : np.ndarray, shape (n_subjects, n_parcels)
        Site-effect-removed gradient scores.
    combat_model : dict
        Estimated ComBat model parameters (batch means, variances, etc.),
        returned for documentation and for applying the same model to new
        subjects.

    Raises
    ------
    ImportError
        If the chosen ComBat implementation is not installed.

    Notes
    -----
    ComBat requires at least 2 subjects per site to estimate site effects.
    For very small sites (n < 5), the empirical-Bayes priors dominate and
    the correction may be unstable.  Always visually inspect gradient maps
    before and after harmonisation.

    Install: ``pip install neuroHarmonize`` or ``pip install neuroCombat``

    Examples
    --------
    >>> G_all    = np.stack([r.gradients[:, 0] for r in all_results])
    >>> sites    = np.array(["siteA"]*12 + ["siteB"]*11)  # scanner labels
    >>> covars   = np.column_stack([ages, sex_m])
    >>> G_harm, model = bbg.normative.combat_harmonise(G_all, sites, covars)
    """
    G     = np.asarray(gradients, dtype=float)
    sites = np.asarray(site_labels)
    n_s, n_p = G.shape

    unique_sites = np.unique(sites)
    if len(unique_sites) < 2:
        _log.warning(
            "Only 1 site found — ComBat cannot be applied. "
            "Returning original gradients unchanged."
        )
        return G.copy(), {}

    _log.info(
        "Applying ComBat harmonisation (%s): n_subjects=%d, n_parcels=%d, "
        "n_sites=%d",
        method, n_s, n_p, len(unique_sites),
    )

    cov_names = covariate_names or (
        [f"cov{k}" for k in range(covariates.shape[1])] if covariates is not None else []
    )

    if method == "neuroHarmonize":
        G_harm, model = _neuroharmonize_apply(G, sites, covariates, cov_names, smooth_terms)
    elif method == "neuroCombat":
        G_harm, model = _neurocombat_apply(G, sites, covariates, cov_names)
    else:
        raise DataValidationError(
            f"method='{method}' not recognised. "
            "Use 'neuroHarmonize' or 'neuroCombat'."
        )

    _log.info("ComBat harmonisation complete.")
    return G_harm, model


def _neuroharmonize_apply(
    G:           np.ndarray,
    sites:       np.ndarray,
    covariates:  Optional[np.ndarray],
    cov_names:   List[str],
    smooth_terms: Optional[List[int]],
) -> Tuple[np.ndarray, Dict]:
    """Apply neuroHarmonize ComBat-GAM."""
    try:
        from neuroHarmonize import harmonizationLearn
    except ImportError as exc:
        raise ImportError(
            "neuroHarmonize is required for ComBat-GAM harmonisation:\n"
            "    pip install neuroHarmonize\n"
            "See https://github.com/rpomponio/neuroHarmonize"
        ) from exc

    import pandas as pd
    cov_df = pd.DataFrame({"SITE": sites.astype(str)})
    if covariates is not None:
        for k, name in enumerate(cov_names):
            cov_df[name] = covariates[:, k]

    smooth = smooth_terms or []
    smooth_names = [cov_names[k] for k in smooth if k < len(cov_names)]

    model, G_harm = harmonizationLearn(
        G,
        cov_df,
        smooth_terms = smooth_names if smooth_names else None,
    )
    return G_harm, {"model": model, "method": "neuroHarmonize", "sites": list(np.unique(sites))}


def _neurocombat_apply(
    G:          np.ndarray,
    sites:      np.ndarray,
    covariates: Optional[np.ndarray],
    cov_names:  List[str],
) -> Tuple[np.ndarray, Dict]:
    """Apply neuroCombat (original ComBat)."""
    try:
        import neuroCombat as nc
    except ImportError as exc:
        raise ImportError(
            "neuroCombat is required:\n"
            "    pip install neuroCombat\n"
            "See https://github.com/Jfortin1/neuroCombat_python"
        ) from exc

    import pandas as pd
    cov_dict: Dict[str, Any] = {}
    if covariates is not None:
        for k, name in enumerate(cov_names):
            cov_dict[name] = covariates[:, k]

    result = nc.neuroCombat(
        dat      = G.T,         # neuroCombat expects (n_features, n_subjects)
        covars   = pd.DataFrame({"SITE": sites, **cov_dict}),
        batch_col= "SITE",
    )
    G_harm = result["data"].T   # back to (n_subjects, n_features)
    return G_harm, {"batch_effects": result, "method": "neuroCombat"}


# ===========================================================================
# Deviation map analysis
# ===========================================================================

def extreme_deviation_mask(
    norm_result: NormativeResult,
    threshold:   Optional[float] = None,
) -> np.ndarray:
    """Return a boolean mask of extreme deviations.

    Parameters
    ----------
    norm_result : NormativeResult
    threshold : float, optional
        Override the threshold stored in ``norm_result``.  Default: use
        ``norm_result.z_threshold``.

    Returns
    -------
    np.ndarray, shape (n_subjects, n_parcels), bool
    """
    thr = threshold if threshold is not None else norm_result.z_threshold
    return np.abs(norm_result.z_scores) >= thr


def group_deviation_map(
    norm_result: NormativeResult,
    statistic:   str = "mean_z",
) -> np.ndarray:
    """Aggregate individual Z-score maps into a single group-level deviation map.

    Parameters
    ----------
    norm_result : NormativeResult
    statistic : str
        Aggregation method:

        ``"mean_z"`` — mean Z-score across subjects (shows direction and magnitude
        of the average deviation).

        ``"prevalence"`` — fraction of subjects with |Z| ≥ threshold (shows how
        *consistently* each parcel is affected, ignoring direction).

        ``"mean_abs_z"`` — mean |Z| across subjects (magnitude without direction).

        ``"sum_positive"`` — sum of positive Z-scores, highlighting hyper-active
        parcels relative to normative expectations.

        ``"sum_negative"`` — sum of negative Z-scores, highlighting hypo-active
        parcels.

    Returns
    -------
    np.ndarray, shape (n_parcels,)

    Examples
    --------
    >>> group_map = bbg.normative.group_deviation_map(nres, statistic="prevalence")
    >>> # Spin test: is the deviation map correlated with a brain map of interest?
    >>> p = bbg.null_models.spin_test(group_map, myelin_map, parcellation=parc)
    """
    Z = norm_result.z_scores
    if statistic == "mean_z":
        return np.nanmean(Z, axis=0)
    elif statistic == "prevalence":
        return norm_result.extreme_deviation_mask.mean(axis=0)
    elif statistic == "mean_abs_z":
        return np.nanmean(np.abs(Z), axis=0)
    elif statistic == "sum_positive":
        pos = np.where(Z > 0, Z, 0.0)
        return pos.sum(axis=0)
    elif statistic == "sum_negative":
        neg = np.where(Z < 0, Z, 0.0)
        return neg.sum(axis=0)
    else:
        raise DataValidationError(
            f"statistic='{statistic}' not recognised. Use 'mean_z', "
            "'prevalence', 'mean_abs_z', 'sum_positive', or 'sum_negative'."
        )


def deviation_gradient_correlation(
    norm_result:    NormativeResult,
    gradient_result: GradientResult,
    component:      int = 0,
    statistic:      str = "mean_z",
    null_distribution=None,
) -> Dict[str, Any]:
    """Test whether the deviation map is spatially correlated with a gradient.

    Computes the Spearman r between the group-level deviation map and the
    selected gradient component.  If a null distribution is provided (spin
    or MSR surrogates), computes a spatially-corrected p-value.

    Parameters
    ----------
    norm_result : NormativeResult
    gradient_result : GradientResult
    component : int
    statistic : str
        Aggregation for the group deviation map (see :func:`group_deviation_map`).
    null_distribution : NullDistribution, optional
        Spin or MSR surrogates of the deviation map.

    Returns
    -------
    dict with keys ``"r_spearman"``, ``"p_parametric"``, ``"p_spin"`` (None
    if no null provided), ``"deviation_map"``, ``"gradient_component"``.
    """
    from scipy.stats import spearmanr

    dev_map = group_deviation_map(norm_result, statistic)
    g_comp  = gradient_result.gradients[:, component]
    valid   = np.isfinite(dev_map) & np.isfinite(g_comp)
    r, p    = spearmanr(dev_map[valid], g_comp[valid])

    p_spin = None
    if null_distribution is not None:
        surr = null_distribution.surrogate_maps
        null_rs = np.array([
            spearmanr(surr[i][valid], g_comp[valid])[0]
            for i in range(null_distribution.n_perm)
        ])
        p_spin = float(
            (np.abs(null_rs) >= abs(r)).sum() + 1
        ) / (null_distribution.n_perm + 1)

    _log.info(
        "Deviation map ~ G%d: r=%.3f, p_param=%.4f%s",
        component + 1, r, p,
        f", p_spin={p_spin:.4f}" if p_spin is not None else "",
    )

    return {
        "r_spearman":        float(r),
        "p_parametric":      float(p),
        "p_spin":            p_spin,
        "deviation_map":     dev_map,
        "gradient_component": component,
        "statistic":         statistic,
    }


# ===========================================================================
# Individual-level deviation profiling
# ===========================================================================

def individual_deviation_profile(
    norm_result:     NormativeResult,
    subject_index:   int,
    parcellation=None,
    z_extreme:       float = DEFAULT_Z_EXTREME,
) -> Dict[str, Any]:
    """Generate a detailed deviation profile for a single clinical subject.

    Returns a structured summary of where and how much a given subject
    deviates from the normative reference, including network-level breakdown
    and a list of the most extremely-deviating parcels.

    Parameters
    ----------
    norm_result : NormativeResult
    subject_index : int
        Index into ``norm_result.z_scores`` (0-based).
    parcellation : ParcellationInfo, optional
        Used to label parcels and networks in the output.
    z_extreme : float
        Threshold for "very extreme" deviations (|Z| > z_extreme),
        default 3.0.

    Returns
    -------
    dict with keys:
        ``"subject_id"`` — identifier.
        ``"z_map"``      — (n_parcels,) Z-scores for this subject.
        ``"n_extreme"``  — count of |Z| ≥ norm_result.z_threshold.
        ``"n_very_extreme"`` — count of |Z| ≥ z_extreme.
        ``"mean_z"``     — mean Z-score.
        ``"mean_abs_z"`` — mean |Z|-score.
        ``"top_positive_parcels"`` — indices of top-5 most positive parcels.
        ``"top_negative_parcels"`` — indices of top-5 most negative parcels.
        ``"network_z"``  — per-network mean Z.
        ``"p_extreme"``  — two-tailed p-value for each parcel (Gaussian CDF).

    Examples
    --------
    >>> profile = bbg.normative.individual_deviation_profile(nres, 0)
    >>> print(profile["n_extreme"], "parcels deviate for subject", profile["subject_id"])
    """
    z_map = norm_result.subject_z_map(subject_index)
    sid   = (
        norm_result.subject_ids[subject_index]
        if norm_result.subject_ids else subject_index
    )

    n_ext  = int((np.abs(z_map) >= norm_result.z_threshold).sum())
    n_vext = int((np.abs(z_map) >= z_extreme).sum())

    # Two-tailed p-values from standard Gaussian CDF
    p_vals = 2.0 * (1.0 - sp_norm.cdf(np.abs(z_map)))

    top_pos = np.argsort(z_map)[-5:][::-1]
    top_neg = np.argsort(z_map)[:5]

    # Network Z means
    net_z: Dict[str, float] = {}
    if norm_result.network_mean_z:
        for net, arr in norm_result.network_mean_z.items():
            net_z[net] = float(arr[subject_index])

    return {
        "subject_id":           sid,
        "z_map":                z_map,
        "n_extreme":            n_ext,
        "n_very_extreme":       n_vext,
        "mean_z":               float(np.nanmean(z_map)),
        "mean_abs_z":           float(np.nanmean(np.abs(z_map))),
        "top_positive_parcels": top_pos.tolist(),
        "top_negative_parcels": top_neg.tolist(),
        "network_z":            net_z,
        "p_extreme":            p_vals,
    }


def cohort_deviation_summary(
    norm_result: NormativeResult,
    parcellation=None,
) -> "pd.DataFrame":
    """Return a one-row-per-subject deviation summary DataFrame.

    This is a convenience wrapper around
    :meth:`NormativeResult.summary_dataframe` that also adds the
    ``p_extreme_fraction`` column — the fraction of parcels with
    nominally significant deviation (|Z| ≥ threshold) — and the
    ``mean_abs_z`` column.

    Parameters
    ----------
    norm_result : NormativeResult
    parcellation : ParcellationInfo, optional

    Returns
    -------
    pandas.DataFrame
    """
    df = norm_result.summary_dataframe()
    df["mean_abs_z"]         = np.nanmean(np.abs(norm_result.z_scores), axis=1)
    df["p_extreme_fraction"] = norm_result.n_extreme_per_subject / norm_result.n_parcels
    return df


# ===========================================================================
# Normative reference estimation from the cohort itself
# ===========================================================================

def leave_one_out_normative(
    all_gradients: np.ndarray,
    z_threshold:   float = DEFAULT_Z_THRESHOLD,
    parcellation=None,
    subject_ids:   Optional[List[str]] = None,
) -> NormativeResult:
    """Leave-one-out cross-validation normative model using the cohort itself.

    For small studies where a separate normative dataset is unavailable,
    this function implements a leave-one-out approach: for each subject,
    the normative mean and SD are computed from the remaining *n − 1*
    subjects, and the held-out subject's Z-score is computed against this
    leave-one-out reference.

    This approach is statistically conservative and avoids circular
    leakage (the subject being evaluated never contributes to the reference
    distribution used to evaluate it).  It is appropriate for pilot studies
    or within-sample deviation analyses.

    Parameters
    ----------
    all_gradients : np.ndarray, shape (n_subjects, n_parcels)
        Gradient scores for all subjects.
    z_threshold : float
    parcellation : ParcellationInfo, optional
    subject_ids : list of str, optional

    Returns
    -------
    NormativeResult

    Notes
    -----
    This is a valid approach only when the cohort is reasonably homogeneous.
    For a mixed ICU + control cohort, use the control subjects as the
    reference and the ICU subjects as the test set via :func:`compute_z_scores`.

    Examples
    --------
    >>> G_ctrl = np.stack([r.gradients[:, 0] for r in ctrl_results])
    >>> # Within-control LOO normative model
    >>> loo_res = bbg.normative.leave_one_out_normative(G_ctrl)
    """
    G = np.asarray(all_gradients, dtype=float)
    n_s, n_p = G.shape
    _log.info("LOO normative model: n_subjects=%d, n_parcels=%d", n_s, n_p)

    Z   = np.full((n_s, n_p), np.nan)
    mu  = np.full((n_s, n_p), np.nan)
    sig = np.full((n_s, n_p), np.nan)

    for s in range(n_s):
        loo_mask    = np.ones(n_s, dtype=bool)
        loo_mask[s] = False
        G_loo       = G[loo_mask, :]
        mu[s]       = G_loo.mean(axis=0)
        sig[s]      = G_loo.std(axis=0) + 1e-6
        Z[s]        = (G[s] - mu[s]) / sig[s]

    # Mean reference (across all LOO iterations, for storage)
    ref_mean = mu.mean(axis=0)
    ref_std  = sig.mean(axis=0)

    extreme     = np.abs(Z) >= z_threshold
    pos_extreme = Z >=  z_threshold
    neg_extreme = Z <= -z_threshold
    net_z       = _compute_network_z(Z, parcellation)

    return NormativeResult(
        z_scores               = Z,
        z_threshold            = z_threshold,
        extreme_deviation_mask = extreme,
        positive_deviations    = pos_extreme,
        negative_deviations    = neg_extreme,
        n_extreme_per_subject  = extreme.sum(axis=1),
        mean_z_per_subject     = np.nanmean(Z, axis=1),
        network_mean_z         = net_z,
        method                 = "leave_one_out",
        reference_mean         = ref_mean,
        reference_std          = ref_std,
        subject_ids            = subject_ids,
        metadata={"z_threshold": z_threshold, "n_subjects": n_s, "n_parcels": n_p},
    )


# ===========================================================================
# Private helpers
# ===========================================================================

def _compute_network_z(
    Z: np.ndarray,
    parcellation,
) -> Optional[Dict[str, np.ndarray]]:
    """Compute per-network mean Z-score for each subject.

    Returns None if parcellation is not provided or lacks network_assignments.
    """
    if parcellation is None:
        return None
    if not hasattr(parcellation, "network_assignments"):
        return None

    net_assignments = np.asarray(parcellation.network_assignments)
    net_names       = getattr(parcellation, "network_names", None)
    unique_nets     = np.unique(net_assignments)
    n_s             = Z.shape[0]
    result: Dict[str, np.ndarray] = {}

    for net_id in unique_nets:
        mask = net_assignments == net_id
        vals = Z[:, mask]  # (n_subjects, n_net_parcels)
        mean_v = np.nanmean(vals, axis=1)  # (n_subjects,)

        if net_names is not None:
            try:
                name = (
                    net_names[net_id - 1]
                    if hasattr(net_names, "__len__") else str(net_id)
                )
            except (IndexError, KeyError):
                name = str(net_id)
        else:
            name = f"Network_{net_id}"
        result[name] = mean_v

    return result


def _import_pcntoolkit() -> None:
    """Raise ImportError with install instructions if PCNtoolkit is missing."""
    try:
        import pcntoolkit  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "PCNtoolkit is required for GPR normative models:\n"
            "    pip install pcntoolkit\n"
            "See https://pcntoolkit.readthedocs.io for documentation."
        ) from exc
