"""
examples/02_statistical_pipeline.py
====================================
Complete worked example of the **BayBrainGrads statistical pipeline**:
SC-FC coupling, Bayesian hierarchical modelling, and normative deviation
analysis.

This script assumes you have already run ``01_basic_gradient_pipeline.py``
(or equivalent) and have gradient results available.  For demo purposes we
generate synthetic data that mimics the statistical properties of a real
ICU + control cohort (n_ICU=12, n_ctrl=11, Schaefer-200).

The workflow demonstrated here is the methodologically correct sequence for
a small-sample clinical gradient study:

1. Compute SC-FC coupling maps for each subject.
2. Compare coupling between groups (permutation test).
3. Fit a Bayesian hierarchical group-comparison model for gradient scores.
4. Fit a Bayesian clinical regression (gradient ~ SOFA score).
5. Compute normative Z-score deviation maps against HCP reference.
6. Leave-one-out normative model within the control group.
7. Individual deviation profiling for a single ICU subject.

Dependencies (beyond BayBrainGrads core)
-----------------------------------------
    pip install pymc arviz  # for Bayesian models
    pip install neuroHarmonize  # optional, for ComBat
"""

import numpy as np
import sys
import os

# Adjust this path if running from a different working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import baybraingrads as bbg

# ---------------------------------------------------------------------------
# 0. Reproducibility
# ---------------------------------------------------------------------------
bbg.set_random_seed(2024)
rng = np.random.default_rng(2024)

print("=" * 70)
print("BayBrainGrads | Statistical Pipeline (scfc + bayesian + normative)")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Synthetic data generation
#    We mimic a Schaefer-200 / Yeo-7 setup:
#    - 200 parcels, 7 networks
#    - ICU group (n=12): reduced gradient range + reduced SC-FC coupling
#    - Control group (n=11): normative-like gradient structure
# ---------------------------------------------------------------------------
N_PARCELS  = 200
N_NETS     = 7
N_ICU      = 12
N_CTRL     = 11
N_COMP     = 3

# Simulated network assignments (equal-size networks for demo)
parcels_per_net   = N_PARCELS // N_NETS
network_assign    = np.repeat(np.arange(1, N_NETS + 1), parcels_per_net)
network_assign    = np.append(network_assign, np.ones(N_PARCELS - len(network_assign)))
NETWORK_NAMES     = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic",
                     "Cont", "Default"]

# HCP-like template gradient (principal axis runs Vis → DMN)
g1_template = np.linspace(-1.5, 1.5, N_PARCELS)   # G1: unimodal → transmodal
g2_template = np.sin(np.linspace(0, 2 * np.pi, N_PARCELS)) * 0.8  # G2
g3_template = rng.normal(0, 0.3, N_PARCELS)
template    = np.column_stack([g1_template, g2_template, g3_template])

# Generate individual gradient scores
def _make_gradients(n_subjects, template, noise_sd=0.3, scale_g1=1.0, seed=None):
    rng_l = np.random.default_rng(seed)
    mats  = []
    for _ in range(n_subjects):
        g = template.copy()
        g[:, 0] *= scale_g1   # ICU: reduced G1 range
        g        = g + rng_l.normal(0, noise_sd, g.shape)
        mats.append(g)
    return mats  # list of (200, 3) arrays

ctrl_gradients_list = _make_gradients(N_CTRL, template, noise_sd=0.3, scale_g1=1.0, seed=10)
icu_gradients_list  = _make_gradients(N_ICU,  template, noise_sd=0.5, scale_g1=0.6, seed=20)

# Wrap into GradientResult objects
from baybraingrads.utils import GradientResult

def _to_result(g_arr, sid):
    return GradientResult(
        gradients    = g_arr,
        lambdas      = np.array([0.45, 0.20, 0.10]),
        n_components = N_COMP,
        alignment    = "hcp_template",
        kernel       = "normalized_angle",
        approach     = "dm",
        sparsity     = 0.10,
        subject_id   = sid,
    )

ctrl_results = [_to_result(g, f"CTRL_{i:02d}") for i, g in enumerate(ctrl_gradients_list)]
icu_results  = [_to_result(g, f"ICU_{i:02d}")  for i, g in enumerate(icu_gradients_list)]

# Synthetic FC + SC connectivity matrices
def _make_connectivity(gradient_scores, kind="FC", noise=0.1, seed=None):
    """Produce a synthetic connectivity matrix partially determined by gradient structure."""
    from baybraingrads.utils import ConnectivityData
    rng_l = np.random.default_rng(seed)
    # FC ~ cosine similarity between gradient profiles
    G  = gradient_scores / (np.linalg.norm(gradient_scores, axis=1, keepdims=True) + 1e-6)
    fc = G @ G.T + rng_l.normal(0, noise, (N_PARCELS, N_PARCELS))
    fc = (fc + fc.T) / 2
    np.fill_diagonal(fc, 0)
    return ConnectivityData(matrix=fc.astype(float), kind=kind)

ctrl_fc = [_make_connectivity(g, "FC", noise=0.15, seed=i)    for i, g in enumerate(ctrl_gradients_list)]
ctrl_sc = [_make_connectivity(g, "SC", noise=0.30, seed=i+50) for i, g in enumerate(ctrl_gradients_list)]
icu_fc  = [_make_connectivity(g, "FC", noise=0.20, seed=i+100) for i, g in enumerate(icu_gradients_list)]
icu_sc  = [_make_connectivity(g, "SC", noise=0.40, seed=i+150) for i, g in enumerate(icu_gradients_list)]

print("\n[DATA] Synthetic cohort created:")
print(f"  Controls: n={N_CTRL}, ICU: n={N_ICU}, parcels={N_PARCELS}, networks={N_NETS}")


# ============================================================
# PART 1 — SC-FC Coupling
# ============================================================
print("\n" + "─" * 60)
print("PART 1 | SC-FC Coupling Analysis")
print("─" * 60)

# 1a. Individual coupling maps — this creates one SCFCCouplingResult per subject
print("\n[1a] Computing per-subject SC-FC coupling maps...")
from baybraingrads.utils import ConnectivityData

# Build a minimal ParcellationInfo-like object for network summaries
class DemoParcellation:
    network_assignments = network_assign.astype(int)
    network_names       = NETWORK_NAMES

demo_parc = DemoParcellation()

# Compute coupling for all subjects
ctrl_coupling_list = [
    bbg.scfc.compute_coupling(ctrl_fc[i], ctrl_sc[i], parcellation=demo_parc)
    for i in range(N_CTRL)
]
icu_coupling_list = [
    bbg.scfc.compute_coupling(icu_fc[i], icu_sc[i], parcellation=demo_parc)
    for i in range(N_ICU)
]

print(f"  Mean coupling (controls): {np.mean([r.mean_coupling for r in ctrl_coupling_list]):.3f}")
print(f"  Mean coupling (ICU):      {np.mean([r.mean_coupling for r in icu_coupling_list]):.3f}")

# 1b. Multilinear gradient model
print("\n[1b] Multilinear gradient model (Vázquez-Rodríguez et al., 2019)...")
grp_gradient = _to_result(template, "GROUP")
ml_result = bbg.scfc.multilinear_gradient_model(
    ctrl_fc[0], ctrl_sc[0], grp_gradient, component=0
)
print(f"  G1 variance explained (SC+FC): R²={ml_result['r2_full']:.3f}")
print(f"  β_SC={ml_result['beta_sc']:.3f}, β_FC={ml_result['beta_fc']:.3f}")

# 1c. Group comparison of coupling maps
print("\n[1c] Permutation test: ICU vs control coupling (n_perm=1000)...")
coupling_diff = bbg.scfc.compare_coupling_groups(
    icu_coupling_list, ctrl_coupling_list, n_perm=1_000, random_state=42
)
n_sig = int(coupling_diff["significant_map"].sum())
print(f"  FDR-significant parcels: {n_sig} / {N_PARCELS}")
print(f"  Mean |Cohen's d|: {np.abs(coupling_diff['cohens_d']).mean():.3f}")

# 1d. SC-FC decoupling index
print("\n[1d] SC-FC Decoupling Index for ICU subject 0...")
di = bbg.scfc.scfc_decoupling_index(icu_coupling_list[0], parcellation=demo_parc)
print(f"  Decoupling Index: {di['decoupling_index']:.3f}")
print(f"  Unimodal: {di['mean_unimodal']:.3f}, Transmodal: {di['mean_transmodal']:.3f}")


# ============================================================
# PART 2 — Bayesian Hierarchical Models
# ============================================================
print("\n" + "─" * 60)
print("PART 2 | Bayesian Hierarchical Inference")
print("─" * 60)

# 2a. Build HCP-informed priors from the template gradient
print("\n[2a] Building HCP-informed priors from group-mean template...")
hcp_prior = bbg.bayesian.HCPInformedPriors.from_gradient_result(
    grp_gradient,
    network_assignments = network_assign.astype(int),
)
print(f"  Prior network means (G1): {hcp_prior.network_means[:, 0]}")

# 2b. Scalar group comparison model (per-subject mean G1 score)
print("\n[2b] Fitting Bayesian group comparison model (G1 eccentricity)...")
icu_g1_mean  = np.array([r.gradients[:, 0].mean() for r in icu_results])
ctrl_g1_mean = np.array([r.gradients[:, 0].mean() for r in ctrl_results])

bayes_grp = bbg.bayesian.fit_group_comparison_model(
    group_a_gradients = icu_g1_mean,
    group_b_gradients = ctrl_g1_mean,
    component         = 0,
    group_a_label     = "ICU",
    group_b_label     = "Control",
    hcp_priors        = hcp_prior,
    draws             = 500,        # reduced for demo speed; use 2000 in real analysis
    tune              = 250,
    chains            = 2,          # use 4 in production
    random_seed       = 42,
)
print(f"  Model converged: {bayes_grp.converged}")
print(f"  Divergences: {bayes_grp.divergences}")
delta = bayes_grp.posterior_mean("delta_global")
hdi   = bayes_grp.hdi("delta_global")
print(f"  Posterior mean Δ (ICU − Control): {delta:.3f}")
print(f"  89% HDI: [{hdi['lower']:.3f}, {hdi['upper']:.3f}]")

# Diagnose the model
diag = bbg.bayesian.model_diagnostics(bayes_grp, verbose=True)

# 2c. Clinical regression: gradient ~ SOFA score
print("\n[2c] Clinical regression: G1 hierarchy index ~ SOFA score...")
sofa_scores  = rng.integers(6, 18, size=N_ICU).astype(float)   # synthetic SOFA scores
icu_hi       = np.array([r.gradients[:, 0].std() for r in icu_results])

# Add age as a covariate
icu_ages    = rng.integers(45, 75, size=N_ICU).astype(float)
sex_m       = rng.integers(0, 2, size=N_ICU).astype(float)
covariates  = np.column_stack([icu_ages, sex_m])

bayes_reg = bbg.bayesian.fit_clinical_regression_model(
    gradient_scores = icu_hi,
    predictor       = sofa_scores,
    predictor_name  = "SOFA",
    covariates      = covariates,
    covariate_names = ["age", "sex_male"],
    component       = 0,
    draws           = 500,
    tune            = 250,
    chains          = 2,
    random_seed     = 42,
)
beta_sofa = bayes_reg.posterior_mean("beta_SOFA")
hdi_sofa  = bayes_reg.hdi("beta_SOFA")
r2        = float(bayes_reg.posterior_mean("r2_approx"))
print(f"  β_SOFA: {beta_sofa:.3f} (89% HDI: [{hdi_sofa['lower']:.3f}, {hdi_sofa['upper']:.3f}])")
print(f"  Approximate R²: {r2:.3f}")

# 2d. Normative deviation (Bayesian)
print("\n[2d] Bayesian normative deviation model...")
icu_G1_matrix = np.stack([r.gradients[:, 0] for r in icu_results])  # (12, 200)
hcp_mean_G1   = template[:, 0]
hcp_std_G1    = np.full(N_PARCELS, 0.5)

bayes_norm = bbg.bayesian.fit_normative_deviation_model(
    clinical_gradients = icu_G1_matrix,
    hcp_reference_mean = hcp_mean_G1,
    hcp_reference_std  = hcp_std_G1,
    component          = 0,
    draws              = 500,
    tune               = 250,
    chains             = 2,
    random_seed        = 42,
)
delta_post = bayes_norm.posterior_mean("delta")
delta_z    = bayes_norm.posterior_mean("delta_z")
print(f"  Mean posterior δ: {delta_post.mean():.3f}")
print(f"  Mean |δ_z|: {np.abs(delta_z).mean():.3f}")
print(f"  Parcels with |δ_z| > 1: {(np.abs(delta_z) > 1.0).sum()}")


# ============================================================
# PART 3 — Normative Modelling
# ============================================================
print("\n" + "─" * 60)
print("PART 3 | Normative Deviation Maps")
print("─" * 60)

# 3a. Gaussian Z-score normative model (classical approach)
print("\n[3a] Gaussian Z-score normative model (HCP reference)...")
icu_G1_matrix = np.stack([r.gradients[:, 0] for r in icu_results])
hcp_mean, hcp_std = bbg.normative.load_hcp_normative_params(grp_gradient, component=0)

nres = bbg.normative.compute_z_scores(
    clinical_gradients = icu_G1_matrix,
    reference_mean     = hcp_mean,
    reference_std      = hcp_std,
    z_threshold        = 2.0,
    parcellation       = demo_parc,
    subject_ids        = [r.subject_id for r in icu_results],
)
print(f"  Mean |Z| (ICU cohort): {np.abs(nres.z_scores).mean():.3f}")
print(f"  Mean n_extreme per subject: {nres.n_extreme_per_subject.mean():.1f}")
summary_df = nres.summary_dataframe()
print(f"  Summary DataFrame shape: {summary_df.shape}")
print(summary_df[["n_extreme", "mean_z"]].describe().round(3))

# 3b. Group deviation map
print("\n[3b] Group-level deviation maps...")
dev_mean_z   = bbg.normative.group_deviation_map(nres, statistic="mean_z")
dev_prev     = bbg.normative.group_deviation_map(nres, statistic="prevalence")
print(f"  Mean Z map range: [{dev_mean_z.min():.3f}, {dev_mean_z.max():.3f}]")
print(f"  Prevalence map range: [{dev_prev.min():.3f}, {dev_prev.max():.3f}]")

# Test if deviation map correlates with G1 gradient
dev_grad_corr = bbg.normative.deviation_gradient_correlation(
    nres, grp_gradient, component=0
)
print(f"  Deviation ~ G1 Spearman r={dev_grad_corr['r_spearman']:.3f}, "
      f"p={dev_grad_corr['p_parametric']:.4f}")

# 3c. Individual deviation profile
print("\n[3c] Individual deviation profile for ICU_00...")
profile = bbg.normative.individual_deviation_profile(nres, subject_index=0)
print(f"  Subject: {profile['subject_id']}")
print(f"  n_extreme parcels: {profile['n_extreme']}")
print(f"  n_very_extreme: {profile['n_very_extreme']}")
print(f"  Mean Z: {profile['mean_z']:.3f}")
print(f"  Top positive parcels: {profile['top_positive_parcels']}")
print(f"  Network Z-scores: {profile['network_z']}")

# 3d. Leave-one-out within-control normative model
print("\n[3d] Leave-one-out normative model (within control group)...")
ctrl_G1_matrix = np.stack([r.gradients[:, 0] for r in ctrl_results])
loo_res = bbg.normative.leave_one_out_normative(
    all_gradients = ctrl_G1_matrix,
    z_threshold   = 2.0,
    subject_ids   = [r.subject_id for r in ctrl_results],
)
print(f"  LOO mean |Z| (controls): {np.abs(loo_res.z_scores).mean():.3f}")
print(f"  LOO mean n_extreme: {loo_res.n_extreme_per_subject.mean():.1f}")
print(f"  Expected for Gaussian data (z>2): "
      f"{int(N_PARCELS * 0.05)} parcels (≈5%)")


# ============================================================
# PART 4 — Model comparison (Bayesian)
# ============================================================
print("\n" + "─" * 60)
print("PART 4 | Bayesian Model Comparison")
print("─" * 60)

print("\n[4a] Fitting second clinical model (CRP instead of SOFA)...")
crp_scores = rng.exponential(50, size=N_ICU).astype(float)   # synthetic CRP [mg/L]
bayes_crp  = bbg.bayesian.fit_clinical_regression_model(
    gradient_scores = icu_hi,
    predictor       = crp_scores,
    predictor_name  = "CRP",
    component       = 0,
    draws           = 500,
    tune            = 250,
    chains          = 2,
    random_seed     = 43,
)
print(f"  β_CRP: {bayes_crp.posterior_mean('beta_CRP'):.3f}")

if bayes_reg.loo is not None and bayes_crp.loo is not None:
    print("\n[4b] PSIS-LOO model comparison (SOFA vs CRP)...")
    comparison = bbg.bayesian.compare_models(
        {"G1~SOFA": bayes_reg, "G1~CRP": bayes_crp},
        method="loo",
    )
    print(comparison[["elpd_loo", "p_loo", "elpd_diff"]].round(2))
else:
    print("\n[4b] LOO-CV not available (requires sufficient posterior samples).")


print("\n" + "=" * 70)
print("DONE. Full statistical pipeline completed successfully.")
print("Next steps:")
print("  • Visualise Z-maps with bbg.viz.surface_plot(nres.z_scores[0])")
print("  • Run hippocampal gradient analysis with bbg.hippocampal")
print("  • Apply graph-theoretic analysis with bbg.graph")
print("=" * 70)
