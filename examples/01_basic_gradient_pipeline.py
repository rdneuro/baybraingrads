"""
BayBrainGrads — Tutorial 01: From Connectivity Matrix to Gradient Metrics
=========================================================================

This script walks through the complete first half of the BayBrainGrads
pipeline — from loading connectivity matrices all the way to computing
network-level summary metrics and performing spatially-corrected null tests.

It is designed to mirror the exact workflow for the COVID-19 ICU cohort
(n=23, no control group), but every step runs on synthetic data so the
tutorial is self-contained and requires no real neuroimaging files.

What you will learn
-------------------
1. Loading (or simulating) FC and SC connectivity matrices.
2. Loading the Schaefer-200 / Yeo-7 parcellation metadata.
3. Computing gradients with HCP-template Procrustes alignment.
4. Examining the scree plot and selecting the number of components.
5. Computing eccentricity, within/between-network dispersion, gradient range.
6. Running a spin permutation test to assess whether G1 correlates with a
   synthetic myelination map.
7. Correlating gradient eccentricity with a synthetic clinical severity score.
8. Saving all results to disk for the next pipeline stages.

Prerequisites
-------------
    pip install baybraingrads brainspace nilearn numpy scipy pandas matplotlib

Note: brainspace is required for gradient computation.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# ---- BayBrainGrads imports ----
import baybraingrads as bbg
from baybraingrads import io, parcellation, gradients, metrics, null_models, utils

# ── Reproducibility ──────────────────────────────────────────────────────────
bbg.set_random_seed(2024)
log = bbg.get_logger("tutorial_01")

# =============================================================================
# Step 0 — Directories
# =============================================================================
OUT_DIR = "tutorial_01_outputs"
os.makedirs(OUT_DIR, exist_ok=True)
log.info("Outputs will be saved to: %s", OUT_DIR)


# =============================================================================
# Step 1 — Simulate or load connectivity matrices
# =============================================================================
# In a real study you would call:
#
#   all_fc = io.load_connectivity_batch(
#       sorted(glob.glob("data/fc/sub-*_fc.npz")), kind="FC"
#   )
#
# Here we generate synthetic FC matrices that mimic the statistical properties
# of real resting-state FC:
#   - Block structure matching the Yeo-7 networks.
#   - Physiologically plausible range (~-0.3 to 0.8 correlation).
#   - Subject-to-subject variability added.

N_SUBJECTS = 23
N_PARCELS  = 200

log.info("Simulating %d subjects × %d parcels connectivity matrices...", N_SUBJECTS, N_PARCELS)

# Schaefer-200 Yeo-7 network counts (from Schaefer et al., 2018, Table 1)
_NET_COUNTS = [31, 33, 26, 21, 12, 36, 41]
_BLOCK_CORR = [0.65, 0.70, 0.60, 0.55, 0.45, 0.72, 0.75]  # within-network r
_CROSS_CORR = 0.15                                           # cross-network r

rng = np.random.default_rng(2024)

def _make_fc_matrix(net_counts, block_corr, cross_corr, noise_sd=0.05):
    """Make a synthetic block-structured FC matrix."""
    P    = sum(net_counts)
    base = np.full((P, P), cross_corr)
    idx  = 0
    for n, bc in zip(net_counts, block_corr):
        base[idx:idx+n, idx:idx+n] = bc
        idx += n
    noise  = rng.normal(0, noise_sd, (P, P))
    noise  = (noise + noise.T) / 2.0
    fc     = np.clip(base + noise, -0.9, 0.95)
    np.fill_diagonal(fc, 0.0)
    return fc

all_fc: list = []
for s in range(N_SUBJECTS):
    mat  = _make_fc_matrix(_NET_COUNTS, _BLOCK_CORR, _CROSS_CORR)
    cd   = bbg.utils.ConnectivityData(
        matrix     = mat,
        kind       = "FC",
        subject_id = f"sub-{s+1:02d}",
        metadata   = {"synthetic": True, "run": "rest01"},
    )
    all_fc.append(cd)

log.info("Simulated %d FC matrices.", len(all_fc))

# For demonstration, also simulate a single group-mean SC matrix
sc_mat = rng.exponential(5.0, (N_PARCELS, N_PARCELS))
sc_mat = (sc_mat + sc_mat.T) / 2.0
np.fill_diagonal(sc_mat, 0.0)
group_sc = bbg.utils.ConnectivityData(
    matrix     = np.log1p(sc_mat),
    kind       = "SC",
    subject_id = "group",
    metadata   = {"synthetic": True, "modality": "DWI"},
)
log.info("Simulated group-mean SC matrix.")


# =============================================================================
# Step 2 — Load parcellation metadata
# =============================================================================
# This call first tries nilearn, then BrainSpace, then the built-in table.
log.info("Loading Schaefer-200 / Yeo-7 parcellation...")
parc = parcellation.load_schaefer(n_parcels=200, yeo_networks=7)

log.info(
    "Parcellation loaded: %d parcels, %d networks",
    parc.n_parcels, parc.n_networks,
)
# Inspect the parcel counts per network
table = parcellation.network_summary_table(parc)
print("\n── Yeo-7 network summary (unimodal → transmodal) ──")
print(table.to_string())
print()


# =============================================================================
# Step 3 — Compute gradients
# =============================================================================
# 3a. Group-mean gradient: used as both the scientific result and the
#     Procrustes alignment template for individual subjects.

log.info("Computing group-mean gradient...")
group_result, indiv_results = gradients.compute_group_gradients(
    connectivity_list = all_fc,
    parcellation      = parc,
    n_components      = 3,             # G1, G2, G3
    kernel            = "normalized_angle",
    approach          = "dm",          # diffusion maps
    sparsity          = 0.10,          # retain top 10 % of connections
    alpha             = 0.50,          # Fokker-Planck normalisation
    align_to_hcp      = True,          # Procrustes → HCP S1200 template
    random_state      = 2024,
)

log.info(
    "Group gradient: shape=%s, alignment=%s",
    group_result.gradients.shape, group_result.alignment,
)

# 3b. How much variance do the first 3 gradients explain?
ve = group_result.variance_explained
for k, v in enumerate(ve):
    log.info("  G%d explains %.1f %% of variance", k + 1, v * 100)

print("\n── Gradient variance explained ──")
for k, v in enumerate(ve):
    print(f"  G{k+1}: {v*100:.1f}%")
print()


# =============================================================================
# Step 4 — Scree plot and component selection
# =============================================================================
log.info("Computing scree plot for component selection (max 10 components)...")
n_suggested, lambdas_all = gradients.select_n_components(
    all_fc[0],                      # use first subject as a quick probe
    max_components = 10,
    kernel         = "normalized_angle",
    approach       = "dm",
    sparsity       = 0.10,
    alpha          = 0.50,
    random_state   = 2024,
)
log.info("Elbow detection suggests n_components = %d", n_suggested)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(range(1, len(lambdas_all) + 1), lambdas_all, "o-", color="#2c7bb6", linewidth=2)
ax.axvline(n_suggested, color="#d7191c", linestyle="--",
           label=f"Elbow at K={n_suggested}")
ax.set_xlabel("Component", fontsize=12)
ax.set_ylabel("Eigenvalue", fontsize=12)
ax.set_title("Gradient Scree Plot", fontsize=14)
ax.legend(fontsize=11)
ax.set_xticks(range(1, len(lambdas_all) + 1))
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "scree_plot.pdf"), dpi=150)
log.info("Scree plot saved.")
plt.close(fig)


# =============================================================================
# Step 5 — Compute gradient summary metrics
# =============================================================================
log.info("Computing network-level gradient metrics for the group result...")
group_metrics = metrics.network_metrics(
    group_result, parc, n_gradient_dims=2  # use G1+G2 plane
)

print("\n── Network-level summary metrics ──")
print(group_metrics.summary_table().to_string())
print()

# Individual-level metrics for the full cohort
log.info("Computing metrics for all %d subjects...", len(indiv_results))
cohort_df = metrics.cohort_metrics_dataframe(
    indiv_results, parc, n_gradient_dims=2
)
cohort_df.to_csv(os.path.join(OUT_DIR, "cohort_gradient_metrics.csv"))
log.info("Cohort metrics saved to %s/cohort_gradient_metrics.csv", OUT_DIR)

# The hierarchy index — a single number summarising hierarchy integrity
group_hi = metrics.hierarchy_index(group_result, parc)
log.info("Group hierarchy index (Spearman ρ = %.3f)", group_hi)

indiv_hi = metrics.cohort_hierarchy_indices(indiv_results, parc)
log.info(
    "Individual hierarchy indices: mean=%.3f, std=%.3f, range=[%.3f, %.3f]",
    indiv_hi.mean(), indiv_hi.std(), indiv_hi.min(), indiv_hi.max(),
)

# Eccentricity per network — the key metric linking to hub classification
print("\n── Within-network eccentricity (mean ± std) ──")
for net in group_metrics.network_labels:
    idx   = parc.network_indices(net)
    ecc   = group_metrics.eccentricity[idx]
    print(f"  {net:<12s}: {ecc.mean():.3f} ± {ecc.std():.3f}")
print()


# =============================================================================
# Step 6 — Spin permutation test: G1 vs myelination proxy
# =============================================================================
# Simulate a myelination proxy (T1w/T2w ratio) that correlates with G1
# (this is the expected finding: Margulies et al., 2016).
g1_scores   = group_result.gradients[:, 0]
myelin_proxy = g1_scores + rng.normal(0, 0.15, N_PARCELS)  # known association

log.info("Running spin permutation test: G1 ~ myelination proxy...")
spin_result = null_models.spin_test(
    brain_map   = g1_scores,
    target_map  = myelin_proxy,
    parcellation= parc,
    n_perm      = 1000,              # use 10_000 in production
    method      = "pearson",
    random_state= 2024,
)
print("\n── Spin permutation test: G1 ~ myelin proxy ──")
print(f"  Observed r  = {spin_result['r_obs']:.4f}")
print(f"  p_spin      = {spin_result['p_value']:.4f}")
print()

# Visualise the null distribution
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(spin_result["null_r"], bins=40, color="#aec7e8", edgecolor="white",
        density=True, label="Null distribution (spin)")
ax.axvline(spin_result["r_obs"], color="#d62728", linewidth=2.5,
           label=f"Observed r = {spin_result['r_obs']:.3f}")
ax.set_xlabel("Pearson r (G1 ~ myelination)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Spin Permutation Null Distribution", fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "spin_null_dist.pdf"), dpi=150)
log.info("Spin null distribution plot saved.")
plt.close(fig)


# =============================================================================
# Step 7 — Gradient-severity correlation (within-group, no controls needed)
# =============================================================================
# Simulate a clinical severity score (APACHE-II proxy) that partially
# relates to DMN eccentricity (the expected disease direction).
dmn_ecc = np.array([
    metrics.network_metrics(r, parc, n_gradient_dims=2)
          .eccentricity[parc.network_indices("DMN")].mean()
    for r in indiv_results
])

apache_proxy = -dmn_ecc + rng.normal(0, 0.08, N_SUBJECTS)  # anti-correlated
apache_proxy = (apache_proxy - apache_proxy.min()) / (apache_proxy.ptp() + 1e-9) * 40 + 5

log.info("Testing gradient eccentricity ~ APACHE-II proxy correlation...")
corr_result = metrics.gradient_clinical_correlation(
    results           = indiv_results,
    clinical_values   = apache_proxy,
    parcellation      = parc,
    metric            = "eccentricity",  # per-parcel map
    method            = "spearman",
    n_gradient_dims   = 2,
)
# Top 5 parcels by absolute correlation
top5 = np.argsort(np.abs(corr_result["r"]))[-5:][::-1]
print("\n── Top-5 parcels correlated with APACHE-II proxy (Spearman ρ) ──")
for idx in top5:
    net = parc.parcel_to_network(idx)
    print(f"  Parcel {idx:03d} ({net}): r={corr_result['r'][idx]:.3f}, "
          f"p={corr_result['p_value'][idx]:.4f}")
print()
log.info(
    "Permutation test for scalar DMN eccentricity ~ APACHE proxy..."
)
perm_result = null_models.permutation_test_correlation(
    dmn_ecc, apache_proxy,
    n_perm = 10_000, method = "spearman", random_state = 2024,
)
print(f"  DMN eccentricity ~ APACHE proxy: ρ = {perm_result['r_obs']:.3f}, "
      f"p_perm = {perm_result['p_value']:.4f}\n")


# =============================================================================
# Step 8 — Save gradient results to disk
# =============================================================================
log.info("Saving gradient results...")

# Group result
io.save_gradient_result(
    group_result,
    directory = os.path.join(OUT_DIR, "group"),
    prefix    = "group_",
    overwrite = True,
)

# Individual results
for res in indiv_results:
    sub_dir = os.path.join(OUT_DIR, "individual", res.subject_id or "unknown")
    io.save_gradient_result(res, directory=sub_dir, overwrite=True)

log.info("All %d individual gradient results saved.", len(indiv_results))

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  Tutorial 01 complete!")
print(f"  Outputs in: {OUT_DIR}/")
print()
print("  Next steps (Chat 2 of 3):")
print("  • baybraingrads.scfc   — SC-FC coupling analysis")
print("  • baybraingrads.bayesian — PyMC hierarchical gradient models")
print("  • baybraingrads.normative — Z-score deviation from HCP reference")
print("="*60 + "\n")
