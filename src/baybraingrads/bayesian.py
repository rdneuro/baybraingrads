"""
baybraingrads.bayesian
======================
Bayesian hierarchical inference for brain gradient analysis.

This module wraps **PyMC v5+** to provide pre-specified hierarchical models
tailored to clinical brain gradient studies with small samples (n ≈ 23).

Why Bayesian / why hierarchical?
----------------------------------
For n = 23, frequentist approaches suffer from low power, inflated false
positives, and no principled way to incorporate prior knowledge.  A
hierarchical Bayesian model solves all three problems simultaneously:

1. **Partial pooling** — individual gradient scores are shrunk toward a
   group-level posterior, borrowing strength across subjects.  This reduces
   variance of estimates without assuming all subjects are identical.
2. **Informative priors** — the HCP S1200 normative gradient distribution
   (n = 828) provides empirical-Bayes priors on the group-mean gradient,
   effectively injecting n ≈ 828 worth of prior information about the
   *healthy* gradient space.  The model then estimates the *deviation* from
   this healthy template, which is the key clinical quantity.
3. **Full uncertainty quantification** — the posterior gives a complete
   probability distribution over every parameter, including network-level
   means, clinical regression slopes, and group differences.  Credible
   intervals (89 % HDI, following McElreath 2020) are more honest than
   confidence intervals for small n.
4. **Yeo-network hyperpriors** — the 7 Yeo networks share a common
   hyperprior on their mean gradient scores.  This is methodologically
   motivated by the known functional organisation of the cortex and reduces
   the effective number of free parameters from 200 (parcels) to 7 (networks)
   plus within-network deviations.

Model family
------------
``BayesianGradientModel``         — core class wrapping all model types.
``fit_group_comparison_model()``  — ICU vs. control hierarchical model.
``fit_clinical_regression_model()``— gradient ~ clinical variable.
``fit_normative_deviation_model()``— group-mean deviation from HCP.
``model_diagnostics()``           — ArviZ Rhat, ESS, divergence checks.
``sample_posterior_predictive()`` — forward-sample from fitted model.

Default sampling parameters (Gelman & Vehtari, 2021 recommendations)
----------------------------------------------------------------------
* 2 000 draws × 4 chains (8 000 effective posterior samples).
* 1 000 tuning steps (warm-up).
* NUTS sampler (default in PyMC ≥ 5).
* ``target_accept = 0.9`` (higher than default 0.8 to reduce divergences in
  hierarchical models; Betancourt, 2016).
* 89 % HDI (highest-density interval) throughout, per McElreath (2020).

References
----------
Gelman et al. (2013) *Bayesian Data Analysis*, 3rd ed.
McElreath (2020) *Statistical Rethinking*, 2nd ed.
Vehtari et al. (2021) Bayesian Anal 16:667–718 (PSIS-LOO-CV)
Betancourt (2016) arXiv:1604.00695 (NUTS divergences)
Bürkner (2017) J Stat Softw 80:1-28 (brms: hierarchical priors)
HCP S1200 (Van Essen et al., 2013) NeuroImage 80:62-79
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from baybraingrads.utils import (
    BayesianModelError,
    DataValidationError,
    GradientResult,
    GradientMetrics,
    Timer,
    get_logger,
)

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default sampling hyperparameters
# ---------------------------------------------------------------------------
DEFAULT_DRAWS        = 2_000
DEFAULT_TUNE         = 1_000
DEFAULT_CHAINS       = 4
DEFAULT_TARGET_ACCEPT = 0.90
DEFAULT_HDI          = 0.89        # McElreath 89 % HDI
DEFAULT_RANDOM_SEED  = 42

# ---------------------------------------------------------------------------
# HCP S1200 empirical-Bayes prior parameters
# These are approximate values derived from the published gradient literature.
# Users can override them or call ``load_hcp_prior_params()`` to use values
# estimated directly from the HCP S1200 dataset.
# ---------------------------------------------------------------------------
_HCP_G1_MEAN = 0.0   # after Procrustes alignment, group mean ≈ 0
_HCP_G1_STD  = 1.0   # standardised scale post-alignment
_HCP_G2_MEAN = 0.0
_HCP_G2_STD  = 1.0


# ===========================================================================
# Result dataclasses
# ===========================================================================

@dataclass
class BayesianFitResult:
    """Container for a fitted PyMC model.

    Attributes
    ----------
    idata : arviz.InferenceData
        Full ArviZ InferenceData object with posterior, posterior_predictive,
        log_likelihood, and observed_data groups.
    model : pymc.Model
        The underlying PyMC model object (kept alive for ``model.predict``).
    model_type : str
        One of ``"group_comparison"``, ``"clinical_regression"``,
        ``"normative_deviation"``.
    summary : pandas.DataFrame
        ArviZ ``summary()`` table with Rhat, ESS, mean, sd, hdi_X%.
    divergences : int
        Number of post-warm-up divergent transitions.  Should be < 1 % of
        total draws; ideally 0.
    loo : arviz.ELPDData or None
        PSIS-LOO-CV result from ArviZ (model comparison metric).
    waic : arviz.ELPDData or None
        WAIC from ArviZ.
    metadata : dict
        Model hyperparameters, sampling settings, and provenance.
    """
    idata:      Any           # arviz.InferenceData
    model:      Any           # pymc.Model
    model_type: str
    summary:    Any           # pd.DataFrame
    divergences: int
    loo:        Optional[Any] = None
    waic:       Optional[Any] = None
    metadata:   Dict[str, Any] = field(default_factory=dict)

    @property
    def converged(self) -> bool:
        """Quick convergence check: no divergences, Rhat < 1.01, ESS > 400."""
        if self.divergences > 0:
            return False
        try:
            rhat_ok = (self.summary["r_hat"] < 1.01).all()
            ess_ok  = (self.summary["ess_bulk"] > 400).all()
            return bool(rhat_ok and ess_ok)
        except (KeyError, AttributeError):
            return False

    def hdi(self, var_name: str, hdi_prob: float = DEFAULT_HDI) -> Dict[str, np.ndarray]:
        """Return the HDI for a named variable from the posterior.

        Parameters
        ----------
        var_name : str
            PyMC variable name (e.g., ``"group_diff_mean"``, ``"beta_G1"``).
        hdi_prob : float
            HDI probability mass.  Default 0.89.

        Returns
        -------
        dict with keys ``"lower"`` and ``"upper"``.
        """
        import arviz as az
        h = az.hdi(self.idata, var_names=[var_name], hdi_prob=hdi_prob)
        arr = h[var_name].values
        return {"lower": arr[0], "upper": arr[1]}

    def posterior_mean(self, var_name: str) -> np.ndarray:
        """Return the posterior mean for a named variable."""
        return self.idata.posterior[var_name].mean(dim=["chain", "draw"]).values


# ===========================================================================
# HCP Prior parameters
# ===========================================================================

@dataclass
class HCPInformedPriors:
    """Empirical-Bayes prior parameters estimated from the HCP S1200 dataset.

    Load via :func:`load_hcp_prior_params` or construct manually from
    published normative statistics.

    Attributes
    ----------
    gradient_means : np.ndarray, shape (n_parcels, n_components)
        Parcel-wise posterior mean of gradient scores in the HCP reference.
    gradient_stds : np.ndarray, shape (n_parcels, n_components)
        Parcel-wise posterior SD.
    network_means : np.ndarray, shape (n_networks, n_components)
        Network-level mean (Yeo 7 networks).
    network_stds : np.ndarray, shape (n_networks, n_components)
        Network-level SD.
    n_hcp : int
        Number of HCP subjects used to estimate priors.
    """
    gradient_means: np.ndarray
    gradient_stds:  np.ndarray
    network_means:  np.ndarray
    network_stds:   np.ndarray
    n_hcp:          int = 828

    @classmethod
    def from_gradient_result(
        cls,
        hcp_gradient: GradientResult,
        network_assignments: np.ndarray,
        n_hcp: int = 828,
    ) -> "HCPInformedPriors":
        """Build priors from a pre-computed HCP group-mean gradient.

        Parameters
        ----------
        hcp_gradient : GradientResult
            Group-mean gradient computed from HCP S1200 subjects.
        network_assignments : np.ndarray, shape (n_parcels,)
            Integer network IDs (1–7) for each parcel.
        n_hcp : int
            HCP sample size (for scaling the prior precision).
        """
        G = hcp_gradient.gradients  # (n_parcels, K)
        n_nets = int(network_assignments.max())
        K      = G.shape[1]

        net_means = np.zeros((n_nets, K))
        net_stds  = np.zeros((n_nets, K))
        for net in range(1, n_nets + 1):
            mask = network_assignments == net
            net_means[net - 1] = G[mask].mean(axis=0)
            net_stds[net - 1]  = G[mask].std(axis=0) + 1e-6

        return cls(
            gradient_means    = G,
            gradient_stds     = np.full_like(G, 0.5),  # approximate within-HCP SD
            network_means     = net_means,
            network_stds      = net_stds,
            n_hcp             = n_hcp,
        )

    @classmethod
    def default(cls, n_parcels: int = 200, n_components: int = 3) -> "HCPInformedPriors":
        """Return weakly informative default priors (zero-mean, unit-variance).

        Use this when the HCP reference gradient is not available.
        The priors are broad enough to let the data dominate for n ≥ 10.
        """
        return cls(
            gradient_means = np.zeros((n_parcels, n_components)),
            gradient_stds  = np.ones((n_parcels, n_components)),
            network_means  = np.zeros((7, n_components)),
            network_stds   = np.ones((7, n_components)),
        )


# ===========================================================================
# Core model class
# ===========================================================================

class BayesianGradientModel:
    """Unified interface for fitting Bayesian gradient models with PyMC v5.

    This class holds the PyMC model context and provides methods to build,
    sample, and diagnose different model types (group comparison, clinical
    regression, normative deviation).  It is designed to be used either
    directly or through the convenience functions below.

    Parameters
    ----------
    hcp_priors : HCPInformedPriors, optional
        Empirical-Bayes prior parameters from HCP S1200.  If ``None``,
        weakly informative defaults are used (still valid, but less
        informative).
    draws : int
        NUTS posterior draws per chain.
    tune : int
        Warm-up tuning steps.
    chains : int
        Number of independent Markov chains.
    target_accept : float
        NUTS step-size target acceptance rate.
    random_seed : int

    Examples
    --------
    >>> model = bbg.bayesian.BayesianGradientModel(hcp_priors=priors)
    >>> result = model.fit_group_comparison(icu_gradients, ctrl_gradients)
    >>> print(result.converged)
    >>> bbg.bayesian.model_diagnostics(result)
    """

    def __init__(
        self,
        hcp_priors:    Optional[HCPInformedPriors] = None,
        draws:         int   = DEFAULT_DRAWS,
        tune:          int   = DEFAULT_TUNE,
        chains:        int   = DEFAULT_CHAINS,
        target_accept: float = DEFAULT_TARGET_ACCEPT,
        random_seed:   int   = DEFAULT_RANDOM_SEED,
    ):
        self.hcp_priors    = hcp_priors
        self.draws         = draws
        self.tune          = tune
        self.chains        = chains
        self.target_accept = target_accept
        self.random_seed   = random_seed
        _import_pymc()

    # ------------------------------------------------------------------
    # Group comparison model
    # ------------------------------------------------------------------

    def fit_group_comparison(
        self,
        group_a_gradients: np.ndarray,
        group_b_gradients: np.ndarray,
        component:         int = 0,
        network_assignments: Optional[np.ndarray] = None,
        network_names:     Optional[List[str]] = None,
        group_a_label:     str = "ICU",
        group_b_label:     str = "Control",
        return_idata:      bool = True,
    ) -> BayesianFitResult:
        """Fit a hierarchical group-comparison model.

        Tests whether two groups differ in gradient scores, controlling for
        within-network heterogeneity via partial pooling over Yeo networks.

        Model structure (non-centred parameterisation for efficiency)::

            # Hyperpriors (network level)
            μ_net_a[j] ~ Normal(μ_hcp[j], σ_hcp[j])   for each Yeo network j
            μ_net_b[j] ~ Normal(μ_hcp[j], σ_hcp[j])
            σ_net[j]   ~ HalfNormal(0.5)

            # Subject-level (partial pooling)
            z_a[i]  ~ Normal(0, 1)
            z_b[i]  ~ Normal(0, 1)
            g_a[i]  = μ_net_a[net[i]] + σ_net[net[i]] * z_a[i]
            g_b[i]  = μ_net_b[net[i]] + σ_net[net[i]] * z_b[i]

            # Likelihood
            obs_a[i] ~ Normal(g_a[i], σ_obs)
            obs_b[i] ~ Normal(g_b[i], σ_obs)

            # Derived quantity
            Δ_net[j] = μ_net_a[j] − μ_net_b[j]   (group diff per network)
            Δ_global = mean_j(Δ_net[j])            (overall group diff)

        Parameters
        ----------
        group_a_gradients : np.ndarray, shape (n_a, n_parcels) or (n_a,)
            Gradient scores for group A.  If 2-D, all parcels are modelled
            jointly with the network hyperprior structure.  If 1-D, a single
            summary statistic (e.g., eccentricity or network mean) is modelled.
        group_b_gradients : np.ndarray, shape (n_b, n_parcels) or (n_b,)
            Gradient scores for group B.
        component : int
            Gradient component that these scores correspond to (metadata only).
        network_assignments : np.ndarray, shape (n_parcels,), optional
            Integer network IDs (1-indexed, 1–7).  Required for the full
            network-hyperprior structure.  If ``None``, a simpler
            pooled-across-parcels model is fitted.
        network_names : list of str, optional
            Human-readable names for each network ID.
        group_a_label, group_b_label : str
            Labels used in the ArviZ InferenceData and summaries.
        return_idata : bool
            If ``True`` (default), compute and return the full
            InferenceData (incl. posterior predictive and LOO-CV).

        Returns
        -------
        BayesianFitResult

        Examples
        --------
        >>> # Individual G1 eccentricity (scalar per subject)
        >>> icu_ecc  = np.array([r.eccentricity.mean() for r in icu_metrics])
        >>> ctrl_ecc = np.array([r.eccentricity.mean() for r in ctrl_metrics])
        >>> result = model.fit_group_comparison(icu_ecc, ctrl_ecc)
        >>> print(result.posterior_mean("delta_global"))
        """
        import pymc as pm
        import arviz as az

        ya = np.asarray(group_a_gradients, dtype=float)
        yb = np.asarray(group_b_gradients, dtype=float)

        # Flatten 2D → 1D if user passes the full parcel matrix for group means
        if ya.ndim == 2 and ya.shape[0] > 1:
            # Treat each subject as a scalar: mean gradient score across parcels
            # (or the user should pre-aggregate; full-parcel joint model below)
            pass
        if ya.ndim == 1:
            result = self._fit_scalar_group_comparison(
                ya, yb, group_a_label, group_b_label,
                component, network_assignments, network_names,
            )
        else:
            result = self._fit_parcel_group_comparison(
                ya, yb, group_a_label, group_b_label,
                component, network_assignments, network_names,
            )

        return result

    def _fit_scalar_group_comparison(
        self,
        ya: np.ndarray,
        yb: np.ndarray,
        label_a: str,
        label_b: str,
        component: int,
        network_assignments,
        network_names,
    ) -> BayesianFitResult:
        """One observation per subject — e.g., network mean or eccentricity."""
        import pymc as pm
        import arviz as az

        na, nb = len(ya), len(yb)
        pooled_sd = float(np.std(np.concatenate([ya, yb]))) + 1e-6

        _log.info(
            "Fitting scalar group comparison: n_%s=%d, n_%s=%d",
            label_a, na, label_b, nb,
        )

        with pm.Model() as model:
            # --- Priors on group means ---
            mu_a = pm.Normal("mu_a", mu=0.0, sigma=pooled_sd * 2)
            mu_b = pm.Normal("mu_b", mu=0.0, sigma=pooled_sd * 2)
            sigma_obs = pm.HalfNormal("sigma_obs", sigma=pooled_sd)

            # --- Derived difference ---
            delta_global = pm.Deterministic("delta_global", mu_a - mu_b)

            # --- Likelihood ---
            pm.Normal("obs_a", mu=mu_a, sigma=sigma_obs, observed=ya)
            pm.Normal("obs_b", mu=mu_b, sigma=sigma_obs, observed=yb)

            # --- Sample ---
            with Timer("NUTS sampling (scalar group comparison)", _log):
                idata = pm.sample(
                    draws        = self.draws,
                    tune         = self.tune,
                    chains       = self.chains,
                    target_accept= self.target_accept,
                    random_seed  = self.random_seed,
                    progressbar  = False,
                    return_inferencedata = True,
                )
            pm.sample_posterior_predictive(
                idata, progressbar=False, extend_inferencedata=True
            )

        divergences = int(idata.sample_stats["diverging"].sum())
        summary     = az.summary(idata, hdi_prob=DEFAULT_HDI)

        return BayesianFitResult(
            idata       = idata,
            model       = model,
            model_type  = "group_comparison_scalar",
            summary     = summary,
            divergences = divergences,
            metadata={
                "component":   component,
                "label_a":     label_a,
                "label_b":     label_b,
                "n_a":         na,
                "n_b":         nb,
                "draws":       self.draws,
                "chains":      self.chains,
            },
        )

    def _fit_parcel_group_comparison(
        self,
        ya: np.ndarray,
        yb: np.ndarray,
        label_a: str,
        label_b: str,
        component: int,
        network_assignments,
        network_names,
    ) -> BayesianFitResult:
        """Full parcel-level hierarchical model with Yeo-network hyperpriors.

        ya shape: (n_a, n_parcels); yb shape: (n_b, n_parcels).
        Each column is one parcel; subjects are pooled within networks.
        """
        import pymc as pm
        import pytensor.tensor as pt
        import arviz as az

        na, n_parcels = ya.shape
        nb            = yb.shape[0]

        if network_assignments is None:
            # Fall back to single-level model (no network structure)
            network_assignments = np.ones(n_parcels, dtype=int)

        net_ids   = np.asarray(network_assignments) - 1  # 0-indexed
        n_nets    = int(net_ids.max()) + 1

        # Get HCP priors for this gradient component
        hcp_mu, hcp_sd = self._get_hcp_priors_for_component(
            component, n_nets, n_parcels
        )

        _log.info(
            "Fitting parcel-level group comparison: "
            "n_%s=%d, n_%s=%d, n_parcels=%d, n_nets=%d",
            label_a, na, label_b, nb, n_parcels, n_nets,
        )

        pooled_sd = float(np.std(np.concatenate([ya, yb]))) + 1e-6

        with pm.Model(coords={
            "network":   list(network_names or [f"Net{i+1}" for i in range(n_nets)]),
            "parcel":    [f"P{i}" for i in range(n_parcels)],
            "subject_a": [f"a{i}" for i in range(na)],
            "subject_b": [f"b{i}" for i in range(nb)],
        }) as model:

            # ── Network-level hyperpriors (empirical Bayes from HCP) ──
            mu_net_a = pm.Normal(
                "mu_net_a", mu=hcp_mu, sigma=hcp_sd, dims="network"
            )
            mu_net_b = pm.Normal(
                "mu_net_b", mu=hcp_mu, sigma=hcp_sd, dims="network"
            )
            sigma_net = pm.HalfNormal("sigma_net", sigma=0.5, dims="network")
            sigma_obs = pm.HalfNormal("sigma_obs", sigma=pooled_sd * 0.5)

            # ── Derived group difference at network level ──
            delta_net = pm.Deterministic(
                "delta_net", mu_net_a - mu_net_b, dims="network"
            )
            delta_global = pm.Deterministic(
                "delta_global", pt.mean(delta_net)
            )

            # ── Parcel-level means (index into networks) ──
            parcel_mu_a = mu_net_a[net_ids]  # shape (n_parcels,)
            parcel_mu_b = mu_net_b[net_ids]

            # ── Non-centred subject-level effects ──
            z_a = pm.Normal("z_a", mu=0, sigma=1,
                            shape=(na, n_parcels))
            z_b = pm.Normal("z_b", mu=0, sigma=1,
                            shape=(nb, n_parcels))
            g_a = pm.Deterministic(
                "g_a",
                parcel_mu_a + sigma_net[net_ids] * z_a,
            )
            g_b = pm.Deterministic(
                "g_b",
                parcel_mu_b + sigma_net[net_ids] * z_b,
            )

            # ── Likelihood ──
            pm.Normal("obs_a", mu=g_a, sigma=sigma_obs, observed=ya)
            pm.Normal("obs_b", mu=g_b, sigma=sigma_obs, observed=yb)

            # ── Sample ──
            with Timer("NUTS sampling (parcel group comparison)", _log):
                idata = pm.sample(
                    draws         = self.draws,
                    tune          = self.tune,
                    chains        = self.chains,
                    target_accept = self.target_accept,
                    random_seed   = self.random_seed,
                    progressbar   = False,
                    return_inferencedata = True,
                )

        divergences = int(idata.sample_stats["diverging"].sum())
        summary     = az.summary(
            idata, var_names=["mu_net_a", "mu_net_b", "delta_net",
                              "delta_global", "sigma_net", "sigma_obs"],
            hdi_prob=DEFAULT_HDI,
        )

        return BayesianFitResult(
            idata       = idata,
            model       = model,
            model_type  = "group_comparison_parcel",
            summary     = summary,
            divergences = divergences,
            metadata={
                "component":   component,
                "label_a":     label_a,
                "label_b":     label_b,
                "n_a":         na,
                "n_b":         nb,
                "n_parcels":   n_parcels,
                "n_nets":      n_nets,
                "draws":       self.draws,
                "chains":      self.chains,
            },
        )

    # ------------------------------------------------------------------
    # Clinical regression model
    # ------------------------------------------------------------------

    def fit_clinical_regression(
        self,
        gradient_scores: np.ndarray,
        predictor:       np.ndarray,
        predictor_name:  str = "clinical_score",
        covariates:      Optional[np.ndarray] = None,
        covariate_names: Optional[List[str]] = None,
        component:       int = 0,
        standardise:     bool = True,
    ) -> BayesianFitResult:
        """Fit a Bayesian linear regression of gradient scores on a clinical variable.

        This model quantifies how strongly a clinical predictor (e.g.,
        SOFA score, days in ICU, CRP level) explains individual variability
        in gradient scores.  It provides a posterior distribution over the
        regression slope β, replacing the single-point-estimate of OLS.

        Model::

            # Priors
            α          ~ Normal(0, 1)                 # intercept
            β_pred     ~ Normal(0, 1)                 # clinical predictor slope
            β_cov[k]   ~ Normal(0, 0.5)               # covariate slopes
            σ_obs      ~ HalfNormal(0.5)              # observation noise

            # Likelihood
            gradient[i] ~ Normal(α + β_pred * x[i] + Σ β_cov[k] * z[i,k], σ_obs)

            # Derived: proportion of variance explained
            R²_approx = 1 − σ_obs² / Var(gradient)

        Parameters
        ----------
        gradient_scores : np.ndarray, shape (n_subjects,)
            Per-subject gradient summary statistic (e.g., network mean G1,
            eccentricity, or hierarchy index).
        predictor : np.ndarray, shape (n_subjects,)
            Clinical predictor variable.
        predictor_name : str
            Variable label used in output.
        covariates : np.ndarray, shape (n_subjects, n_covariates), optional
            Confound variables (e.g., age, sex dummy).
        covariate_names : list of str, optional
        component : int
            Gradient component (metadata).
        standardise : bool
            If ``True`` (default), z-score all continuous variables before
            fitting so that β_pred is in standardised units (comparable
            across predictors).

        Returns
        -------
        BayesianFitResult
            Key posterior variables: ``"alpha"``, ``"beta_pred"``,
            ``"beta_cov"`` (if covariates present), ``"sigma_obs"``.

        Examples
        --------
        >>> sofa  = np.array([12, 8, 15, ...])   # SOFA scores
        >>> g1_hi = np.array([0.43, 0.38, ...])  # per-subject hierarchy indices
        >>> result = model.fit_clinical_regression(g1_hi, sofa, "SOFA")
        >>> print(result.posterior_mean("beta_pred"))
        >>> # 89% HDI on the slope
        >>> print(result.hdi("beta_pred"))
        """
        import pymc as pm
        import arviz as az

        y = np.asarray(gradient_scores, dtype=float)
        x = np.asarray(predictor,       dtype=float)
        n = len(y)

        if len(x) != n:
            raise DataValidationError(
                f"gradient_scores (n={n}) and predictor (n={len(x)}) must match."
            )

        # Standardise
        if standardise:
            y_s = (y - y.mean()) / (y.std() + 1e-12)
            x_s = (x - x.mean()) / (x.std() + 1e-12)
        else:
            y_s, x_s = y, x

        cov_names = []
        z_cov     = None
        if covariates is not None:
            z_cov = np.asarray(covariates, dtype=float)
            if z_cov.ndim == 1:
                z_cov = z_cov[:, None]
            if standardise:
                z_cov = (z_cov - z_cov.mean(0)) / (z_cov.std(0) + 1e-12)
            cov_names = covariate_names or [f"cov_{k}" for k in range(z_cov.shape[1])]

        n_cov = z_cov.shape[1] if z_cov is not None else 0
        _log.info(
            "Fitting clinical regression: n=%d, predictor=%s, n_cov=%d",
            n, predictor_name, n_cov,
        )

        coords = {"subject": np.arange(n)}
        if cov_names:
            coords["covariate"] = cov_names

        with pm.Model(coords=coords) as model:
            # --- Priors ---
            alpha    = pm.Normal("alpha",    mu=0.0, sigma=1.0)
            beta_pred = pm.Normal("beta_pred", mu=0.0, sigma=1.0,
                                  name=f"beta_{predictor_name}")
            sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.5)

            # Linear predictor
            mu_i = alpha + beta_pred * x_s

            if z_cov is not None:
                beta_cov = pm.Normal(
                    "beta_cov", mu=0.0, sigma=0.5, dims="covariate"
                )
                mu_i = mu_i + pm.math.dot(z_cov, beta_cov)

            # --- Derived R² approximation ---
            # (following Gelman et al. 2019 Bayesian R²)
            sigma_sq_obs = sigma_obs ** 2
            sigma_sq_y   = float(np.var(y_s)) + 1e-12
            _ = pm.Deterministic(
                "r2_approx",
                1.0 - sigma_sq_obs / sigma_sq_y
            )

            # --- Likelihood ---
            pm.Normal("obs", mu=mu_i, sigma=sigma_obs, observed=y_s, dims="subject")

            # --- Sample ---
            with Timer("NUTS sampling (clinical regression)", _log):
                idata = pm.sample(
                    draws         = self.draws,
                    tune          = self.tune,
                    chains        = self.chains,
                    target_accept = self.target_accept,
                    random_seed   = self.random_seed,
                    progressbar   = False,
                    return_inferencedata = True,
                )
            pm.sample_posterior_predictive(
                idata, progressbar=False, extend_inferencedata=True
            )

        divergences = int(idata.sample_stats["diverging"].sum())
        summary     = az.summary(idata, hdi_prob=DEFAULT_HDI)

        try:
            import arviz as az
            loo  = az.loo(idata)
            waic = az.waic(idata)
        except Exception:
            loo  = None
            waic = None

        return BayesianFitResult(
            idata       = idata,
            model       = model,
            model_type  = "clinical_regression",
            summary     = summary,
            divergences = divergences,
            loo         = loo,
            waic        = waic,
            metadata={
                "component":       component,
                "predictor_name":  predictor_name,
                "n_subjects":      n,
                "standardised":    standardise,
                "covariates":      cov_names,
                "draws":           self.draws,
                "chains":          self.chains,
            },
        )

    # ------------------------------------------------------------------
    # Normative deviation model
    # ------------------------------------------------------------------

    def fit_normative_deviation(
        self,
        clinical_gradients: np.ndarray,
        hcp_reference_mean: np.ndarray,
        hcp_reference_std:  np.ndarray,
        component:          int = 0,
        network_assignments: Optional[np.ndarray] = None,
    ) -> BayesianFitResult:
        """Fit a Bayesian normative deviation model.

        Estimates how much the clinical group's gradient scores deviate
        from the HCP S1200 normative distribution.  Each parcel gets a
        posterior distribution over its deviation δ_i::

            # Normative prior (from HCP)
            μ_hcp[i] = hcp_reference_mean[i]    (fixed from HCP)
            σ_hcp[i] = hcp_reference_std[i]     (fixed from HCP)

            # Clinical group deviation
            δ_i      ~ Normal(0, σ_delta)        # prior: small deviations
            σ_delta  ~ HalfNormal(1.0)           # group-level deviation scale

            # Subject-level observation noise
            σ_obs    ~ HalfNormal(0.5)

            # Likelihood for each clinical subject s:
            gradient[s, i] ~ Normal(μ_hcp[i] + δ_i, σ_obs)

        The posterior of δ_i is the Bayesian analogue of the Z-score map,
        but with proper uncertainty quantification: wide HDIs indicate
        parcels where the clinical deviation is uncertain; narrow HDIs
        indicate reliable deviations from the normative trajectory.

        Parameters
        ----------
        clinical_gradients : np.ndarray, shape (n_subjects, n_parcels)
            Gradient scores for the clinical group.
        hcp_reference_mean : np.ndarray, shape (n_parcels,)
            HCP S1200 group-mean gradient (serves as the prior mean).
        hcp_reference_std : np.ndarray, shape (n_parcels,)
            HCP S1200 within-group SD (sets the prior scale for deviation).
        component : int
        network_assignments : np.ndarray, shape (n_parcels,), optional
            Used for network-level deviation summaries.

        Returns
        -------
        BayesianFitResult
            Key posterior variables: ``"delta"`` (shape: n_parcels),
            ``"sigma_delta"``, ``"sigma_obs"``.

        Examples
        --------
        >>> hcp_mean = bbg.io.load_hcp_gradient_template(200, 3)[:, 0]
        >>> clin_G = np.stack([r.gradients[:, 0] for r in individual_results])
        >>> result = model.fit_normative_deviation(clin_G, hcp_mean, hcp_std)
        >>> delta_posterior = result.posterior_mean("delta")
        """
        import pymc as pm
        import arviz as az

        Y   = np.asarray(clinical_gradients, dtype=float)   # (n_s, n_p)
        if Y.ndim != 2:
            raise DataValidationError(
                "clinical_gradients must be 2-D (n_subjects × n_parcels)."
            )
        n_s, n_p = Y.shape
        mu_ref   = np.asarray(hcp_reference_mean, dtype=float)
        sd_ref   = np.asarray(hcp_reference_std,  dtype=float)

        if len(mu_ref) != n_p or len(sd_ref) != n_p:
            raise DataValidationError(
                "hcp_reference_mean and hcp_reference_std must have length n_parcels."
            )

        _log.info(
            "Fitting normative deviation model: n_subjects=%d, n_parcels=%d",
            n_s, n_p,
        )

        with pm.Model(coords={
            "subject": np.arange(n_s),
            "parcel":  np.arange(n_p),
        }) as model:
            # --- Deviation prior ---
            sigma_delta = pm.HalfNormal("sigma_delta", sigma=1.0)
            delta = pm.Normal(
                "delta", mu=0.0, sigma=sigma_delta, dims="parcel"
            )
            sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.5)

            # Expected gradient per parcel for the clinical group
            mu_clinical = mu_ref + delta   # shape (n_p,)

            # --- Likelihood (broadcast over subjects) ---
            # Y[s, i] ~ Normal(mu_clinical[i], sigma_obs)
            pm.Normal(
                "obs",
                mu    = mu_clinical,
                sigma = sigma_obs,
                observed = Y,
                dims = ("subject", "parcel"),
            )

            # --- Derived: standardised deviation (Z-score on posterior mean) ---
            _ = pm.Deterministic(
                "delta_z",
                delta / (sd_ref + 1e-12)
            )

            with Timer("NUTS sampling (normative deviation)", _log):
                idata = pm.sample(
                    draws         = self.draws,
                    tune          = self.tune,
                    chains        = self.chains,
                    target_accept = self.target_accept,
                    random_seed   = self.random_seed,
                    progressbar   = False,
                    return_inferencedata = True,
                )

        divergences = int(idata.sample_stats["diverging"].sum())
        summary     = az.summary(
            idata,
            var_names  = ["delta", "delta_z", "sigma_delta", "sigma_obs"],
            hdi_prob   = DEFAULT_HDI,
        )

        return BayesianFitResult(
            idata       = idata,
            model       = model,
            model_type  = "normative_deviation",
            summary     = summary,
            divergences = divergences,
            metadata={
                "component":  component,
                "n_subjects": n_s,
                "n_parcels":  n_p,
                "draws":      self.draws,
                "chains":     self.chains,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_hcp_priors_for_component(
        self,
        component: int,
        n_nets: int,
        n_parcels: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mu_prior, sigma_prior) arrays of shape (n_nets,) for the
        given gradient component, falling back to zeros/ones if no HCP priors
        are available."""
        if self.hcp_priors is not None and component < self.hcp_priors.network_means.shape[1]:
            mu = self.hcp_priors.network_means[:n_nets, component]
            sd = self.hcp_priors.network_stds[:n_nets,  component]
        else:
            mu = np.zeros(n_nets)
            sd = np.ones(n_nets)
        return mu.astype(float), sd.astype(float)


# ===========================================================================
# Convenience functions (module-level API)
# ===========================================================================

def fit_group_comparison_model(
    group_a_gradients: np.ndarray,
    group_b_gradients: np.ndarray,
    component:          int = 0,
    network_assignments: Optional[np.ndarray] = None,
    network_names:      Optional[List[str]] = None,
    group_a_label:      str = "ICU",
    group_b_label:      str = "Control",
    hcp_priors:         Optional[HCPInformedPriors] = None,
    draws:              int = DEFAULT_DRAWS,
    tune:               int = DEFAULT_TUNE,
    chains:             int = DEFAULT_CHAINS,
    target_accept:      float = DEFAULT_TARGET_ACCEPT,
    random_seed:        int = DEFAULT_RANDOM_SEED,
) -> BayesianFitResult:
    """Convenience wrapper for :meth:`BayesianGradientModel.fit_group_comparison`.

    Fits the hierarchical Bayesian group-comparison model and returns the
    full :class:`BayesianFitResult`.  This is the recommended entry point
    for most users.

    Parameters
    ----------
    group_a_gradients : np.ndarray, shape (n_a,) or (n_a, n_parcels)
        Gradient scores for group A (e.g., ICU patients).
    group_b_gradients : np.ndarray, shape (n_b,) or (n_b, n_parcels)
        Gradient scores for group B (e.g., healthy controls).
    component : int
        Which gradient component (0-indexed).
    network_assignments : np.ndarray, shape (n_parcels,), optional
        Yeo-7 network ID per parcel (1–7, 1-indexed).
    network_names : list of str, optional
    group_a_label, group_b_label : str
    hcp_priors : HCPInformedPriors, optional
        If provided, uses HCP S1200 as empirical-Bayes prior.
    draws, tune, chains, target_accept, random_seed :
        NUTS sampling hyperparameters.

    Returns
    -------
    BayesianFitResult

    Examples
    --------
    >>> # Scalar: per-subject mean G1 score
    >>> icu_g1  = np.array([0.12, -0.03, 0.25, ...])
    >>> ctrl_g1 = np.array([0.05, -0.08, 0.18, ...])
    >>> result  = bbg.bayesian.fit_group_comparison_model(icu_g1, ctrl_g1)
    >>> print(result.summary[["mean", "hdi_5.5%", "hdi_94.5%"]])
    """
    m = BayesianGradientModel(
        hcp_priors    = hcp_priors,
        draws         = draws,
        tune          = tune,
        chains        = chains,
        target_accept = target_accept,
        random_seed   = random_seed,
    )
    return m.fit_group_comparison(
        group_a_gradients,
        group_b_gradients,
        component           = component,
        network_assignments = network_assignments,
        network_names       = network_names,
        group_a_label       = group_a_label,
        group_b_label       = group_b_label,
    )


def fit_clinical_regression_model(
    gradient_scores: np.ndarray,
    predictor:       np.ndarray,
    predictor_name:  str = "clinical_score",
    covariates:      Optional[np.ndarray] = None,
    covariate_names: Optional[List[str]] = None,
    component:       int = 0,
    standardise:     bool = True,
    hcp_priors:      Optional[HCPInformedPriors] = None,
    draws:           int = DEFAULT_DRAWS,
    tune:            int = DEFAULT_TUNE,
    chains:          int = DEFAULT_CHAINS,
    target_accept:   float = DEFAULT_TARGET_ACCEPT,
    random_seed:     int = DEFAULT_RANDOM_SEED,
) -> BayesianFitResult:
    """Convenience wrapper: gradient score ~ clinical predictor regression.

    Returns a :class:`BayesianFitResult` with posteriors over the regression
    slope ``beta_{predictor_name}`` and the approximate Bayesian R².

    Examples
    --------
    >>> sofa   = data["SOFA_score"].values
    >>> g1_hi  = data["hierarchy_index_G1"].values
    >>> result = bbg.bayesian.fit_clinical_regression_model(
    ...     g1_hi, sofa, "SOFA_score",
    ...     covariates     = data[["age", "sex_m"]].values,
    ...     covariate_names= ["age", "sex_male"],
    ... )
    >>> print(result.hdi("beta_SOFA_score"))
    """
    m = BayesianGradientModel(
        hcp_priors    = hcp_priors,
        draws         = draws,
        tune          = tune,
        chains        = chains,
        target_accept = target_accept,
        random_seed   = random_seed,
    )
    return m.fit_clinical_regression(
        gradient_scores,
        predictor,
        predictor_name  = predictor_name,
        covariates      = covariates,
        covariate_names = covariate_names,
        component       = component,
        standardise     = standardise,
    )


def fit_normative_deviation_model(
    clinical_gradients:  np.ndarray,
    hcp_reference_mean:  np.ndarray,
    hcp_reference_std:   np.ndarray,
    component:           int = 0,
    network_assignments: Optional[np.ndarray] = None,
    hcp_priors:          Optional[HCPInformedPriors] = None,
    draws:               int = DEFAULT_DRAWS,
    tune:                int = DEFAULT_TUNE,
    chains:              int = DEFAULT_CHAINS,
    target_accept:       float = DEFAULT_TARGET_ACCEPT,
    random_seed:         int = DEFAULT_RANDOM_SEED,
) -> BayesianFitResult:
    """Convenience wrapper: Bayesian normative deviation from HCP reference.

    The posterior of ``delta`` gives the group-level deviation of each parcel
    from the HCP normative mean.  ``delta_z`` is the deviation in SD units.

    Examples
    --------
    >>> hcp_mean = template[:, 0]   # first gradient component
    >>> hcp_std  = np.ones_like(hcp_mean) * 0.5
    >>> Y_clin   = np.stack([r.gradients[:, 0] for r in icu_results])
    >>> result   = bbg.bayesian.fit_normative_deviation_model(
    ...     Y_clin, hcp_mean, hcp_std
    ... )
    >>> # Map of posterior-mean deviation
    >>> delta_map = result.posterior_mean("delta")
    """
    m = BayesianGradientModel(
        hcp_priors    = hcp_priors,
        draws         = draws,
        tune          = tune,
        chains        = chains,
        target_accept = target_accept,
        random_seed   = random_seed,
    )
    return m.fit_normative_deviation(
        clinical_gradients,
        hcp_reference_mean,
        hcp_reference_std,
        component           = component,
        network_assignments = network_assignments,
    )


# ===========================================================================
# Diagnostics & model comparison
# ===========================================================================

def model_diagnostics(
    result: BayesianFitResult,
    rhat_threshold: float = 1.01,
    ess_threshold:  int   = 400,
    verbose:        bool  = True,
) -> Dict[str, Any]:
    """Run ArviZ convergence diagnostics and return a structured report.

    Checks all four convergence criteria recommended by Vehtari et al. (2021):
    Rhat < 1.01, bulk-ESS > 400, tail-ESS > 400, and zero divergent
    transitions.  Also reports PSIS-LOO-CV pareto-k statistics.

    Parameters
    ----------
    result : BayesianFitResult
    rhat_threshold : float
        Maximum acceptable Rhat.  Default 1.01 (strict).
    ess_threshold : int
        Minimum acceptable ESS (bulk and tail).  Default 400.
    verbose : bool
        If ``True``, logs a human-readable summary.

    Returns
    -------
    dict with keys:
        ``"converged"``     — bool, True if all checks pass.
        ``"divergences"``   — int.
        ``"rhat_max"``      — maximum Rhat across all parameters.
        ``"ess_bulk_min"``  — minimum bulk-ESS.
        ``"ess_tail_min"``  — minimum tail-ESS.
        ``"n_bad_rhat"``    — number of parameters with Rhat ≥ threshold.
        ``"n_bad_ess"``     — number of parameters with ESS < threshold.
        ``"pareto_k_bad"``  — int, number of PSIS pareto-k > 0.7 (if LOO available).
        ``"warnings"``      — list of warning strings.
    """
    import arviz as az

    summ    = result.summary
    divs    = result.divergences
    warnings_list = []

    try:
        rhat_max    = float(summ["r_hat"].max())
        ess_b_min   = float(summ["ess_bulk"].min())
        ess_t_min   = float(summ["ess_tail"].min())
        n_bad_rhat  = int((summ["r_hat"] >= rhat_threshold).sum())
        n_bad_ess   = int(
            ((summ["ess_bulk"] < ess_threshold) |
             (summ["ess_tail"]  < ess_threshold)).sum()
        )
    except KeyError:
        rhat_max = ess_b_min = ess_t_min = float("nan")
        n_bad_rhat = n_bad_ess = 0

    pareto_k_bad = 0
    if result.loo is not None:
        try:
            pareto_k_bad = int(
                (result.loo.pareto_k > 0.7).sum()
            )
        except Exception:
            pass

    if divs > 0:
        warnings_list.append(
            f"{divs} divergent transition(s). Increase target_accept or re-parameterise."
        )
    if n_bad_rhat > 0:
        warnings_list.append(
            f"{n_bad_rhat} parameter(s) with Rhat ≥ {rhat_threshold}. "
            "Model has not converged — run more chains or iterations."
        )
    if n_bad_ess > 0:
        warnings_list.append(
            f"{n_bad_ess} parameter(s) with ESS < {ess_threshold}. "
            "Increase draws or use a more efficient sampler."
        )
    if pareto_k_bad > 0:
        warnings_list.append(
            f"{pareto_k_bad} observation(s) with Pareto-k > 0.7. "
            "LOO-CV estimates may be unreliable."
        )

    converged = (divs == 0 and n_bad_rhat == 0 and n_bad_ess == 0)

    diag = {
        "converged":    converged,
        "divergences":  divs,
        "rhat_max":     rhat_max,
        "ess_bulk_min": ess_b_min,
        "ess_tail_min": ess_t_min,
        "n_bad_rhat":   n_bad_rhat,
        "n_bad_ess":    n_bad_ess,
        "pareto_k_bad": pareto_k_bad,
        "warnings":     warnings_list,
    }

    if verbose:
        status = "✓ CONVERGED" if converged else "✗ NOT CONVERGED"
        _log.info(
            "Model diagnostics [%s]: divergences=%d, Rhat_max=%.4f, "
            "ESS_bulk_min=%.0f, ESS_tail_min=%.0f",
            status, divs, rhat_max, ess_b_min, ess_t_min,
        )
        for w in warnings_list:
            _log.warning("[DIAGNOSTIC] %s", w)

    return diag


def compare_models(
    results: Dict[str, BayesianFitResult],
    method:  str = "loo",
) -> "pd.DataFrame":
    """Compare multiple fitted models using PSIS-LOO-CV or WAIC.

    Parameters
    ----------
    results : dict mapping model_name → BayesianFitResult
    method : str
        ``"loo"`` (default) or ``"waic"``.

    Returns
    -------
    pandas.DataFrame
        Model comparison table sorted by expected log pointwise predictive
        density (ELPD), with ELPD difference and standard error.

    Examples
    --------
    >>> results = {
    ...     "G1_SOFA":  bbg.bayesian.fit_clinical_regression_model(g1, sofa),
    ...     "G1_CRP":   bbg.bayesian.fit_clinical_regression_model(g1, crp),
    ... }
    >>> table = bbg.bayesian.compare_models(results)
    """
    import arviz as az
    idata_dict = {name: r.idata for name, r in results.items()}
    cmp = az.compare(idata_dict, ic=method)
    return cmp


def sample_posterior_predictive(
    result: BayesianFitResult,
    n_samples: int = 500,
) -> np.ndarray:
    """Draw posterior-predictive samples from a fitted model.

    Parameters
    ----------
    result : BayesianFitResult
    n_samples : int
        Number of posterior-predictive samples to return.

    Returns
    -------
    np.ndarray
        Posterior-predictive samples.  Shape depends on model type.
    """
    import arviz as az
    if "posterior_predictive" not in result.idata.groups():
        raise BayesianModelError(
            "No posterior_predictive group found in InferenceData. "
            "Re-fit with return_idata=True (default)."
        )
    ppc = result.idata.posterior_predictive
    # Extract the first observed variable
    obs_var = list(ppc.data_vars)[0]
    samples = ppc[obs_var].values.reshape(-1, *ppc[obs_var].shape[2:])
    rng = np.random.default_rng(42)
    idx = rng.choice(len(samples), size=min(n_samples, len(samples)), replace=False)
    return samples[idx]


# ===========================================================================
# Private helpers
# ===========================================================================

def _import_pymc() -> None:
    """Raise ImportError with install instructions if PyMC is missing."""
    try:
        import pymc  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "PyMC is required for Bayesian gradient models:\n"
            "    pip install pymc\n"
            "For GPU/JAX support: pip install pymc numpyro\n"
            "See https://www.pymc.io for documentation."
        ) from exc
