# Changelog

All notable changes to BayBrainGrads are documented here.  
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).  
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- ReadTheDocs hosted documentation with Sphinx Gallery examples.
- Full 23-subject pipeline validation on the COVID-19 ICU cohort.
- PyPI release.

---

## [0.1.0] — 2025-01-01

First numbered release. All nine analytical pillars are implemented and
tested. The library is feature-complete for the COVID-19 ICU cohort study
and is designed to be fully general for any small-sample clinical gradient
study using the Schaefer-200/Yeo-7 parcellation.

### Added

**Pillar 1 — `gradients` (674 lines)**

BrainSpace diffusion-map embedding wrapper with clinically validated defaults:
normalised-angle kernel, 10 % sparsity, α = 0.5 Fokker-Planck normalisation,
K = 3 components, and Procrustes alignment to the bundled HCP S1200 gradient
template (`data/atlases/hcp_s1200_gradient_schaefer200.npy`).
`compute_gradients()`, `compute_gradients_batch()`, `align_to_template()`,
`select_n_components()`, `scree_plot()`, and a robust SC fallback wrapper
(`sparsity=0.15`, `kernel="normalized_angle"`) for structural connectivity.

**Pillar 2 — `null_models` (809 lines)**

Four validated null-model families for spatial-autocorrelation-preserving
statistical inference: `spin_test()` (Alexander-Bloch et al., 2018),
`moran_spectral_randomisation()` (Moran eigenvector decomposition),
`brainsmash_surrogates()` (variogram-matched surrogates, Markello & Mišić,
2021), and `eigenstrapping_surrogates()`. A unified `NullDistribution` object
carries the surrogate maps and exposes `p_value()`, `effect_size()`, and
`summary()`.

**Pillar 3 — `scfc` (949 lines)**

SC–FC coupling analysis via per-region Spearman correlation profiles
(`compute_coupling()`) and the multilinear-regression approach of
Vázquez-Rodríguez et al. 2019 (`multilinear_gradient_model()`).
`compare_coupling_groups()` for cross-group permutation testing,
`scfc_decoupling_index()` for a single clinical summary statistic, and
`compute_group_coupling()` for batch processing of n subjects.
`SCFCCouplingResult.as_dataframe()` for easy downstream analysis.

**Pillar 4 — `bayesian` (1,320 lines)**

PyMC v5 hierarchical models with three pre-specified families:
`fit_group_comparison_model()` (two-group with partial pooling),
`fit_clinical_regression_model()` (gradient ~ continuous clinical variable),
and `fit_normative_deviation_model()` (one-sample normative deviation against
an HCP reference). All models use non-centred parameterisation, Yeo-7 network
hyperpriors, empirical-Bayes informative priors from HCP S1200, 2,000 NUTS
draws × 4 chains, target_accept = 0.9, and report 89 % HDI. ArviZ diagnostics
via `model_diagnostics()`. `BayesianModelResult.hdi()`,
`posterior_mean()`, `sample_posterior_predictive()`.

**Pillar 5 — `normative` (1,080 lines)**

`compute_z_scores()` against any reference distribution; `group_deviation_map()`
with five summary statistics (mean_z, prevalence, mean_abs_z, sum_positive,
sum_negative); `leave_one_out_normative()` for internal reference construction;
`individual_deviation_profile()` per subject; `combat_harmonise()` (neuroComBat
wrapper) for multi-site harmonisation; `pcntoolkit_normative_model()` interface.
`NormativeDeviationResult.summary_dataframe()`.

**Pillar 6 — `hippocampal` (1,093 lines)**

The first formal integration of BrainSpace cortical gradients with
HippUnfold/HippoMaps hippocampal surface gradients.
`load_hippunfold_surfaces()`, `load_hippomaps_gradients()`,
`compute_hippocampal_gradients()`, `align_hippocampal_to_cortical()` (three
strategies: sequential, concatenated, bridge).
`compute_hc_cortical_similarity()` for A-P axis vs. cortical gradient
Spearman correlations.

**Pillar 7 — `graph` (863 lines)**

BCTpy wrappers with per-subject and cohort-level interfaces:
`participation_coefficient()`, `module_degree_zscore()`,
`global_efficiency()`, `local_efficiency()`, `clustering_coefficient()`,
`modularity_louvain()`, and `rich_club_coefficient()`. All functions accept
either a raw connectivity matrix or a `ConnectivityData` object and return
structured `GraphMetrics` results with network-level summaries.

**Pillar 8 — `ml` (1,230 lines)**

`nested_cv_classification()` and `nested_cv_regression()` with stratified
inner/outer folds validated for n = 23; `elastic_net_gradient_predictor()`;
`svm_gradient_classifier()`; `shap_gradient_importance()` for parcel-level
feature attribution; `umap_gradient_embedding()` for 2-D visualisation;
`permutation_importance_cv()`. All estimators expose a `NestedCVResult`
with confusion matrices, ROC AUC, permutation p-values, and SHAP summaries.

**Pillar 9 — `viz` (3,385 lines)**

A unified publication-quality figure supermodule: `plot_gradient_brain_surface()`
(surfplot, fsLR-32k), `plot_gradient_scatter()`, `plot_network_violin()`,
`plot_scfc_coupling_map()`, `plot_normative_deviation_map()`,
`plot_bayesian_posterior()` (ArviZ forest/trace/pair), `plot_hippocampal_surface()`
(pyvista/fury), `plot_umap_embedding()`, `plot_shap_summary()`.
All functions accept a `style` parameter ("paper", "poster", "talk") and
output `matplotlib.Figure` objects with correct DPI, font sizes, and colour maps
for direct journal submission.

**Support modules**

`io` (888 lines): `load_connectivity()`, `save_connectivity()`,
`load_connectivity_batch()`, `stack_connectivity()`, `load_gradient_result()`,
`save_gradient_result()`. Supports `.npz`, `.npy`, `.csv`, `.mat` formats.
Fisher-z transformation optional.

`parcellation` (644 lines): `load_schaefer()` with built-in 200-parcel table,
`apply_parcellation_to_surface()`, `parcellate_timeseries()`,
`network_summary_table()`. `ParcellationData` object with `network_mask()`,
`network_indices()`, `split_hemispheres()`.

`utils` (635 lines): All shared dataclasses (`ConnectivityData`,
`GradientResult`, `GradientMetrics`, `NullDistribution`), custom exceptions
(`BayBrainGradsError`, `DataValidationError`, `GradientAlignmentError`,
`BayesianModelError`), `Timer`, `get_logger()`, `set_random_seed()`,
`cohens_d()`, `fisher_z()`, `fisher_z_inv()`.

**Data**

`data/atlases/hcp_s1200_gradient_schaefer200.npy`: Group-average HCP S1200
gradient template for Schaefer-200 parcellation (200 × 3 array, generated
from BrainSpace `load_group_fc('schaefer', scale=200)`). Bundled with the
wheel to avoid requiring an internet connection at runtime.

**Tests**

`tests/test_chat1.py`: 6 test classes covering `utils`, `io`, `parcellation`,
`metrics`, `null_models`, and a full integration smoke-test. Runs without
BrainSpace or any heavy neuroimaging stack (~2 s).

`tests/test_chat2.py`: 9 test classes covering `scfc`, `bayesian` (pymc
optional, marked `slow`), and `normative`. Fast tests run in < 10 s;
full Bayesian suite ~60 s.

`tests/test_chat3.py`: Tests for `graph`, `ml`, and `hippocampal` modules.

**Pipelines (scripts/)**

`pipeline_1_scfc_coupling.py`: End-to-end SC-FC coupling and Bayesian
normative-deviation analysis for the full 23-subject COVID-19 ICU cohort.

`pipeline_2_hippocampal.py`: HippUnfold surface loading, hippocampal gradient
computation, and cortical–hippocampal joint alignment for all subjects.

`generate_hipp_timeseries.py`: Extracts hippocampal surface timeseries from
fMRIPrep-denoised BOLD data (MNI-space) using HippUnfold vertex coordinates.

---

[Unreleased]: https://github.com/your-lab/baybraingrads/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/your-lab/baybraingrads/releases/tag/v0.1.0
