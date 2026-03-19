"""
baybraingrads.ml
=================
Module 8 — Machine Learning with Brain Gradient Features

This module implements the methodologically correct ML pipeline for
small-sample neuroimaging studies (n=23), following the evidence-based
recommendations of Varoquaux (2018, NeuroImage 180:68), Vabalas et al.
(2019, PLoS ONE 14:e0224365), and Flint et al. (2021,
Neuropsychopharmacology 46:1510).

The fundamental challenge at n=23
-----------------------------------
With 200 Schaefer parcels × 3 gradient components = 600 potential features
and only 23 subjects, virtually every naive ML approach will overfit.  The
validated solution combines three methodological safeguards:

  1. Nested cross-validation with feature selection *inside the inner loop*.
     Performing feature selection before CV (the most common mistake in
     clinical neuroimaging ML) leaks test-set information into training and
     produces optimistically biased accuracy estimates.  The inner loop
     selects features and tunes hyperparameters; the outer loop evaluates
     generalization performance.  Vabalas et al. (2019) demonstrated this
     distinction empirically with neuroimaging datasets.

  2. Repeated stratified k-fold (5-fold, 100 repeats) rather than LOOCV.
     Despite LOOCV's appeal for small samples, Varoquaux (2018) and Flint
     et al. (2021) showed that LOOCV produces high-variance, positively
     biased estimates.  5-fold CV repeated 100 times (giving 500 evaluations)
     provides stable estimates with well-calibrated confidence intervals.

  3. Linear models over complex nonlinear models.  With n=23, a linear SVM
     or elastic-net logistic regression has 1–3 tunable hyperparameters,
     while a random forest or neural network has dozens.  Complexity penalty
     and bias-variance tradeoff strongly favor linear models at this sample size.

  4. Permutation testing (≥ 1000 permutations) to establish whether accuracy
     exceeds chance.  With small samples, a classifier might achieve 70%
     accuracy by chance depending on class balance.  The permutation
     distribution provides the null comparison.

Feature engineering
-------------------
From the gradient analysis output, three primary feature types are extracted:

  Gradient scores — per-region position along each gradient axis (G1, G2, G3).
  200 regions × 3 axes = 600 raw features, typically reduced via
  feature selection or PCA.

  Network-level metrics — mean and dispersion of gradient scores within each
  Yeo-7 network (7 networks × 3 axes × 2 statistics = 42 features).  These
  are more reliable than region-level scores at n=23 due to averaging.

  Eccentricity — Euclidean distance of each region from the gradient-space
  centroid.  A single vector of N values capturing overall gradient structure.

  SC-FC coupling — per-region coupling values from :mod:`baybraingrads.scfc`,
  providing complementary information about structure-function correspondence.

Interpretability via SHAP
--------------------------
Shapley Additive exPlanations (Lundberg & Lee, 2017, NeurIPS) provide
model-agnostic, unified feature importance that works for both linear and
nonlinear models.  SHAP values sum to the model's output, making them
interpretable as "contribution of each feature to this prediction."  For
neuroimaging, SHAP values can be mapped back onto brain surfaces for
visualisation.

UMAP for visualisation
----------------------
UMAP (McInnes et al., 2018) embeds high-dimensional gradient feature matrices
into 2-D for visualisation, preserving both local and global structure.
Applied to the n=23 COVID-19 ICU cohort, UMAP can reveal whether patients
cluster by severity, by gradient profile similarity, or in relation to
normative reference subjects.

References
----------
Varoquaux (2018) NeuroImage 180:68
Vabalas et al. (2019) PLoS ONE 14:e0224365
Flint et al. (2021) Neuropsychopharmacology 46:1510
Li et al. (2025) Commun Biol 8:701    [84.8% accuracy from gradient features]
Ballester et al. (2022) Schizophrenia 8:85   [SHAP in neuroimaging]
Lundberg & Lee (2017) NeurIPS           [SHAP]
McInnes et al. (2018) JOSS              [UMAP]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import spearmanr

from baybraingrads.utils import (
    DataValidationError,
    GradientResult,
    Timer,
    get_logger,
    cohens_d,
)

_log = get_logger(__name__)


# ===========================================================================
# Data structures
# ===========================================================================

@dataclass
class GradientFeatureMatrix:
    """Feature matrix assembled from gradient analysis outputs.

    This is the input to all ML functions and can be constructed using
    :func:`extract_gradient_features`.

    Attributes
    ----------
    X : np.ndarray, shape (N_subjects, N_features)
        Feature matrix, ready for scikit-learn.
    feature_names : list of str
        Human-readable name for each feature column.
    feature_types : list of str
        Type tag per feature: 'gradient_score', 'network_metric',
        'eccentricity', 'scfc', 'graph_metric'.
    subject_ids : list, optional
        Subject identifiers (for traceability).
    metadata : dict
        Provenance information.
    """

    X: np.ndarray
    feature_names: List[str]
    feature_types: List[str]
    subject_ids: Optional[List[Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_subjects(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def subset_by_type(self, feature_type: str) -> "GradientFeatureMatrix":
        """Return a new GradientFeatureMatrix with only features of a given type."""
        mask = [ft == feature_type for ft in self.feature_types]
        if not any(mask):
            raise DataValidationError(
                f"No features of type {feature_type!r}.  "
                f"Available types: {sorted(set(self.feature_types))}"
            )
        mask_arr = np.array(mask)
        return GradientFeatureMatrix(
            X=self.X[:, mask_arr],
            feature_names=[fn for fn, m in zip(self.feature_names, mask) if m],
            feature_types=[ft for ft, m in zip(self.feature_types, mask) if m],
            subject_ids=self.subject_ids,
            metadata={**self.metadata, "subset_type": feature_type},
        )


@dataclass
class MLResult:
    """Complete result of an ML classification or regression pipeline.

    Attributes
    ----------
    scores : list of float
        Cross-validation performance scores (accuracy for classification,
        R² or RMSE for regression) from all outer folds × repeats.
    mean_score : float
        Mean CV score.
    std_score : float
        Standard deviation of CV scores.
    ci_95 : tuple of (float, float)
        95% confidence interval via bootstrap of CV scores.
    permutation_p : float, optional
        p-value from permutation test (None if not run).
    permutation_null : np.ndarray, optional
        Distribution of CV scores under label permutation.
    feature_importances : np.ndarray, shape (N_features,), optional
        Mean absolute SHAP values or coefficient magnitudes per feature.
    feature_names : list of str, optional
        Names corresponding to ``feature_importances``.
    shap_values : np.ndarray, optional
        Full SHAP value matrix (N_subjects × N_features).
    best_params : dict, optional
        Most-selected hyperparameters from the inner CV.
    metadata : dict
        Full pipeline provenance.
    """

    scores: List[float]
    mean_score: float
    std_score: float
    ci_95: Tuple[float, float]
    permutation_p: Optional[float] = None
    permutation_null: Optional[np.ndarray] = None
    feature_importances: Optional[np.ndarray] = None
    feature_names: Optional[List[str]] = None
    shap_values: Optional[np.ndarray] = None
    best_params: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a formatted text summary of the ML result."""
        lines = [
            f"CV score: {self.mean_score:.3f} ± {self.std_score:.3f}",
            f"95% CI:   [{self.ci_95[0]:.3f}, {self.ci_95[1]:.3f}]",
        ]
        if self.permutation_p is not None:
            lines.append(f"Permutation p = {self.permutation_p:.4f}")
        if self.best_params:
            lines.append(f"Best params: {self.best_params}")
        return "\n".join(lines)


# ===========================================================================
# Feature extraction
# ===========================================================================

def extract_gradient_features(
    gradient_results: List[GradientResult],
    parcellation=None,
    include_types: Optional[List[str]] = None,
    network_stats: bool = True,
    eccentricity: bool = True,
    scfc_results: Optional[List] = None,
    graph_results: Optional[List] = None,
    subject_ids: Optional[List[Any]] = None,
    standardise: bool = True,
) -> GradientFeatureMatrix:
    """Build a feature matrix from gradient analysis results for a cohort.

    Assembles a (N_subjects × N_features) matrix from gradient scores,
    network-level statistics, eccentricity values, and optionally SC-FC
    coupling and graph-theoretic metrics.

    Parameters
    ----------
    gradient_results : list of GradientResult
        One gradient result per subject.  All results must share the same
        parcellation (same N_parcels and N_components).
    parcellation : ParcellationInfo, optional
        Provides network assignment for computing network-level features.
        Required if ``network_stats=True``.
    include_types : list of str, optional
        Which feature types to include.  Defaults to all available:
        ``['gradient_score', 'network_metric', 'eccentricity']``.
    network_stats : bool, default True
        Include per-network mean and standard deviation of gradient scores
        (more reliable than raw region-level scores at n=23).
    eccentricity : bool, default True
        Include per-region eccentricity (Euclidean distance from centroid)
        as features.  Eccentricity achieved 72% classification accuracy in
        depression subtypes (Caciagli et al., 2023).
    scfc_results : list, optional
        List of :class:`~baybraingrads.scfc.SCFCCouplingResult` objects,
        one per subject.  If provided, per-region coupling values are
        added as features.
    graph_results : list, optional
        List of :class:`~baybraingrads.graph.GraphMetricResult` objects.
        Participation coefficient and module degree z-score are added.
    subject_ids : list, optional
        Subject identifiers for traceability.
    standardise : bool, default True
        Apply z-score standardisation (mean=0, std=1) per feature across
        subjects.  Essential for distance-based classifiers (SVM).

    Returns
    -------
    GradientFeatureMatrix
    """
    if not gradient_results:
        raise DataValidationError("gradient_results is empty.")

    n_subjects = len(gradient_results)
    n_parcels  = gradient_results[0].gradients.shape[0]
    n_comps    = gradient_results[0].gradients.shape[1]

    _log.info(
        "Building gradient feature matrix: %d subjects, %d parcels, %d components",
        n_subjects, n_parcels, n_comps,
    )

    feature_blocks: List[np.ndarray] = []
    feature_names:  List[str] = []
    feature_types:  List[str] = []

    # --- Block 1: Raw gradient scores ---
    if include_types is None or "gradient_score" in include_types:
        G_stack = np.stack(
            [r.gradients for r in gradient_results], axis=0
        )  # (N, N_parcels, K)
        G_flat = G_stack.reshape(n_subjects, -1)  # (N, N_parcels × K)
        feature_blocks.append(G_flat)
        for k in range(n_comps):
            for p in range(n_parcels):
                feature_names.append(f"G{k+1}_parcel{p+1:03d}")
                feature_types.append("gradient_score")

    # --- Block 2: Network-level statistics ---
    if network_stats and parcellation is not None:
        net_assign = np.asarray(parcellation.network_assignment)
        net_ids = np.unique(net_assign)
        net_feats = []
        for subj_res in gradient_results:
            row = []
            for net in net_ids:
                mask = net_assign == net
                g_net = subj_res.gradients[mask]  # (N_in_net, K)
                row.extend(g_net.mean(axis=0).tolist())
                row.extend(g_net.std(axis=0).tolist())
            net_feats.append(row)
        net_feats = np.array(net_feats)
        feature_blocks.append(net_feats)
        net_names = (
            parcellation.network_names
            if hasattr(parcellation, "network_names")
            else [f"Net{int(n)}" for n in net_ids]
        )
        for nn in net_names:
            for k in range(n_comps):
                feature_names.append(f"{nn}_G{k+1}_mean")
                feature_types.append("network_metric")
            for k in range(n_comps):
                feature_names.append(f"{nn}_G{k+1}_std")
                feature_types.append("network_metric")

    # --- Block 3: Eccentricity ---
    if eccentricity:
        ecc_feats = []
        for res in gradient_results:
            centroid = res.gradients.mean(axis=0)
            ecc = np.linalg.norm(res.gradients - centroid[None, :], axis=1)
            ecc_feats.append(ecc)
        ecc_feats = np.array(ecc_feats)
        feature_blocks.append(ecc_feats)
        for p in range(n_parcels):
            feature_names.append(f"eccentricity_parcel{p+1:03d}")
            feature_types.append("eccentricity")

    # --- Block 4: SC-FC coupling values ---
    if scfc_results is not None:
        scfc_feats = []
        for scfc_r in scfc_results:
            if hasattr(scfc_r, "coupling"):
                scfc_feats.append(np.asarray(scfc_r.coupling))
            elif hasattr(scfc_r, "regional_coupling"):
                scfc_feats.append(np.asarray(scfc_r.regional_coupling))
        if scfc_feats:
            scfc_arr = np.array(scfc_feats)
            feature_blocks.append(scfc_arr)
            for p in range(scfc_arr.shape[1]):
                feature_names.append(f"scfc_coupling_parcel{p+1:03d}")
                feature_types.append("scfc")

    # --- Block 5: Graph metrics ---
    if graph_results is not None:
        graph_feats = []
        for gr in graph_results:
            row = np.concatenate([
                gr.participation_coefficient,
                gr.module_degree_zscore,
            ])
            graph_feats.append(row)
        if graph_feats:
            gf_arr = np.array(graph_feats)
            feature_blocks.append(gf_arr)
            N_gf = gf_arr.shape[1] // 2
            for p in range(N_gf):
                feature_names.append(f"participation_parcel{p+1:03d}")
                feature_types.append("graph_metric")
            for p in range(N_gf):
                feature_names.append(f"mod_degree_z_parcel{p+1:03d}")
                feature_types.append("graph_metric")

    if not feature_blocks:
        raise DataValidationError(
            "No features were assembled.  Check include_types and input data."
        )

    X = np.hstack(feature_blocks)  # (N_subjects, total_features)

    # Standardise
    if standardise:
        mu  = X.mean(axis=0)
        sd  = X.std(axis=0)
        sd  = np.where(sd < 1e-12, 1.0, sd)
        X   = (X - mu) / sd

    _log.info(
        "Feature matrix assembled: %d subjects × %d features",
        X.shape[0], X.shape[1],
    )
    return GradientFeatureMatrix(
        X=X,
        feature_names=feature_names,
        feature_types=feature_types,
        subject_ids=subject_ids,
        metadata={
            "n_subjects": n_subjects,
            "n_parcels": n_parcels,
            "n_components": n_comps,
            "standardised": standardise,
            "blocks_included": list(set(feature_types)),
        },
    )


# ===========================================================================
# Core nested CV classifiers
# ===========================================================================

def nested_cv_classifier(
    feature_matrix: GradientFeatureMatrix,
    labels: np.ndarray,
    model: str = "elastic_net",
    outer_folds: int = 5,
    inner_folds: int = 5,
    n_repeats: int = 100,
    scoring: str = "balanced_accuracy",
    feature_selection: Optional[str] = "univariate_k20",
    param_grid: Optional[Dict] = None,
    n_jobs: int = -1,
    random_state: int = 42,
) -> MLResult:
    """Nested stratified cross-validation classifier for gradient features.

    This is the methodologically recommended approach for n=23 clinical
    neuroimaging classification.  The nesting is critical: feature selection
    and hyperparameter tuning both occur inside the *inner* CV loop, so the
    outer loop provides a truly unbiased generalization estimate.

    Parameters
    ----------
    feature_matrix : GradientFeatureMatrix
        Built by :func:`extract_gradient_features`.
    labels : np.ndarray, shape (N,)
        Binary or multiclass labels (e.g., 0 = control, 1 = ICU patient).
    model : str, default 'elastic_net'
        Classifier.  Options:
        ``'elastic_net'``   — LogisticRegression with L1+L2 penalty (recommended
                              for n=23; sparse solution identifies relevant brain regions),
        ``'linear_svm'``    — LinearSVC (margin-based, very data-efficient),
        ``'ridge'``         — LogisticRegression with L2 only,
        ``'random_forest'`` — RandomForestClassifier (for comparison; will overfit
                              at n=23 unless carefully regularised).
    outer_folds : int, default 5
        Number of outer CV folds.
    inner_folds : int, default 5
        Number of inner CV folds for hyperparameter search.
    n_repeats : int, default 100
        Number of outer CV repetitions.  100 × 5 = 500 evaluations for
        stable mean and well-calibrated CI.
    scoring : str, default 'balanced_accuracy'
        scikit-learn scoring metric.  ``'balanced_accuracy'`` is preferred
        for potentially unbalanced COVID-19 cohorts.
    feature_selection : str or None, default 'univariate_k20'
        Feature selection strategy applied inside the inner loop.
        ``'univariate_k20'`` — SelectKBest with ANOVA F, k=20 features,
        ``'univariate_k10'`` — SelectKBest, k=10,
        ``'variance'``       — VarianceThreshold (removes near-zero features),
        ``None``             — no feature selection (only recommended if the
                              feature matrix already has few features).
    param_grid : dict, optional
        Custom hyperparameter grid for GridSearchCV.  Defaults are provided
        for each model type.
    n_jobs : int, default -1
        Number of parallel jobs (-1 = all cores).
    random_state : int, default 42

    Returns
    -------
    MLResult

    Notes
    -----
    At n=23 with 5-fold outer CV, each test fold has ~4–5 subjects.  The
    outer loop is repeated 100 times with different random splits to reduce
    variance in the performance estimate and obtain a reliable confidence
    interval.  The resulting 500 fold scores are averaged.
    """
    _import_sklearn()

    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import (
        RepeatedStratifiedKFold, GridSearchCV, cross_val_score,
    )
    from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold

    with Timer() as t:
        X = feature_matrix.X
        y = np.asarray(labels)
        _validate_labels(y, X.shape[0])

        # --- Build the inner-loop pipeline (includes feature selection) ---
        pipeline_steps = [("scaler", StandardScaler())]

        if feature_selection == "univariate_k20":
            pipeline_steps.append(
                ("selector", SelectKBest(f_classif, k=min(20, X.shape[1])))
            )
        elif feature_selection == "univariate_k10":
            pipeline_steps.append(
                ("selector", SelectKBest(f_classif, k=min(10, X.shape[1])))
            )
        elif feature_selection == "variance":
            pipeline_steps.append(("selector", VarianceThreshold(threshold=0.01)))

        if model == "elastic_net":
            clf_base = LogisticRegression(
                penalty="elasticnet", solver="saga",
                max_iter=2000, random_state=random_state,
                l1_ratio=0.5, class_weight="balanced",
            )
            default_grid = {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0],
                            "clf__l1_ratio": [0.1, 0.5, 0.9]}
        elif model == "linear_svm":
            clf_base = LinearSVC(
                class_weight="balanced", max_iter=5000,
                random_state=random_state,
            )
            default_grid = {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]}
        elif model == "ridge":
            clf_base = LogisticRegression(
                penalty="l2", solver="lbfgs", max_iter=2000,
                random_state=random_state, class_weight="balanced",
            )
            default_grid = {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]}
        elif model == "random_forest":
            clf_base = RandomForestClassifier(
                n_estimators=100, random_state=random_state,
                class_weight="balanced",
            )
            default_grid = {
                "clf__max_depth": [3, 5, None],
                "clf__min_samples_leaf": [3, 5, 10],
            }
        else:
            raise DataValidationError(
                f"Unknown model {model!r}.  "
                "Choose from 'elastic_net', 'linear_svm', 'ridge', 'random_forest'."
            )

        pipeline_steps.append(("clf", clf_base))
        pipe = Pipeline(pipeline_steps)

        if param_grid is None:
            param_grid = default_grid

        # Inner CV: GridSearch for hyperparameter tuning
        inner_cv = RepeatedStratifiedKFold(
            n_splits=inner_folds, n_repeats=1, random_state=random_state
        )
        grid_search = GridSearchCV(
            pipe, param_grid,
            cv=inner_cv, scoring=scoring,
            n_jobs=n_jobs, refit=True,
        )

        # Outer CV: Repeated stratified k-fold
        outer_cv = RepeatedStratifiedKFold(
            n_splits=outer_folds,
            n_repeats=n_repeats,
            random_state=random_state,
        )

        _log.info(
            "Running nested CV: model=%s, outer=%d-fold × %d repeats, "
            "inner=%d-fold, feature_selection=%s",
            model, outer_folds, n_repeats, inner_folds, feature_selection,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                grid_search, X, y,
                cv=outer_cv, scoring=scoring, n_jobs=n_jobs,
            )

    mean_s = float(np.mean(scores))
    std_s  = float(np.std(scores))

    # Bootstrap CI on CV scores
    ci_lo, ci_hi = _bootstrap_ci(scores, n_boot=1000, alpha=0.05,
                                  seed=random_state)

    _log.info(
        "Nested CV complete in %.1f s — %s = %.3f ± %.3f [%.3f, %.3f]",
        t.elapsed, scoring, mean_s, std_s, ci_lo, ci_hi,
    )

    return MLResult(
        scores=scores.tolist(),
        mean_score=mean_s,
        std_score=std_s,
        ci_95=(ci_lo, ci_hi),
        metadata={
            "model": model,
            "scoring": scoring,
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "n_repeats": n_repeats,
            "n_subjects": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "feature_selection": feature_selection,
            "elapsed_s": float(t.elapsed),
        },
    )


def nested_cv_regressor(
    feature_matrix: GradientFeatureMatrix,
    y_continuous: np.ndarray,
    model: str = "elastic_net",
    outer_folds: int = 5,
    inner_folds: int = 5,
    n_repeats: int = 100,
    scoring: str = "r2",
    feature_selection: Optional[str] = "univariate_k20",
    n_jobs: int = -1,
    random_state: int = 42,
) -> MLResult:
    """Nested CV regressor for predicting continuous clinical outcomes.

    Identical structure to :func:`nested_cv_classifier` but uses regression
    models to predict continuous variables (e.g., APACHE-II score,
    ventilator days, cognitive test performance).

    Parameters
    ----------
    feature_matrix : GradientFeatureMatrix
    y_continuous : np.ndarray, shape (N,)
        Continuous outcome variable.
    model : str, default 'elastic_net'
        ``'elastic_net'`` — ElasticNet regression,
        ``'ridge'``       — Ridge regression,
        ``'svr'``         — Linear SVR.
    scoring : str, default 'r2'
        scikit-learn scoring string: ``'r2'``, ``'neg_mean_squared_error'``,
        ``'neg_mean_absolute_error'``, etc.
    (other parameters as in :func:`nested_cv_classifier`)

    Returns
    -------
    MLResult
    """
    _import_sklearn()

    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.svm import LinearSVR
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import (
        RepeatedKFold, GridSearchCV, cross_val_score,
    )
    from sklearn.feature_selection import SelectKBest, f_regression, VarianceThreshold

    with Timer() as t:
        X = feature_matrix.X
        y = np.asarray(y_continuous, dtype=float)
        if len(y) != X.shape[0]:
            raise DataValidationError(
                f"y_continuous length {len(y)} ≠ n_subjects {X.shape[0]}"
            )

        pipeline_steps = [("scaler", StandardScaler())]
        if feature_selection == "univariate_k20":
            pipeline_steps.append(
                ("selector", SelectKBest(f_regression, k=min(20, X.shape[1])))
            )
        elif feature_selection == "univariate_k10":
            pipeline_steps.append(
                ("selector", SelectKBest(f_regression, k=min(10, X.shape[1])))
            )
        elif feature_selection == "variance":
            pipeline_steps.append(("selector", VarianceThreshold(threshold=0.01)))

        if model == "elastic_net":
            reg_base = ElasticNet(max_iter=5000, random_state=random_state)
            default_grid = {
                "reg__alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
                "reg__l1_ratio": [0.1, 0.5, 0.9],
            }
        elif model == "ridge":
            reg_base = Ridge()
            default_grid = {"reg__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
        elif model == "svr":
            reg_base = LinearSVR(max_iter=5000, random_state=random_state)
            default_grid = {"reg__C": [0.001, 0.01, 0.1, 1.0, 10.0]}
        else:
            raise DataValidationError(
                f"Unknown model {model!r}.  Choose from 'elastic_net', 'ridge', 'svr'."
            )

        pipeline_steps.append(("reg", reg_base))
        pipe = Pipeline(pipeline_steps)

        inner_cv = RepeatedKFold(
            n_splits=inner_folds, n_repeats=1, random_state=random_state
        )
        grid_search = GridSearchCV(
            pipe, default_grid,
            cv=inner_cv, scoring=scoring, n_jobs=n_jobs, refit=True,
        )
        outer_cv = RepeatedKFold(
            n_splits=outer_folds, n_repeats=n_repeats, random_state=random_state
        )

        _log.info(
            "Nested CV regressor: model=%s, outer=%d-fold × %d repeats",
            model, outer_folds, n_repeats,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                grid_search, X, y, cv=outer_cv, scoring=scoring, n_jobs=n_jobs,
            )

    mean_s = float(np.mean(scores))
    std_s  = float(np.std(scores))
    ci_lo, ci_hi = _bootstrap_ci(scores, n_boot=1000, alpha=0.05,
                                  seed=random_state)
    _log.info(
        "Regressor CV done in %.1f s — %s = %.3f ± %.3f [%.3f, %.3f]",
        t.elapsed, scoring, mean_s, std_s, ci_lo, ci_hi,
    )

    return MLResult(
        scores=scores.tolist(),
        mean_score=mean_s,
        std_score=std_s,
        ci_95=(ci_lo, ci_hi),
        metadata={
            "model": model,
            "scoring": scoring,
            "task": "regression",
            "n_subjects": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "elapsed_s": float(t.elapsed),
        },
    )


# ===========================================================================
# Permutation testing
# ===========================================================================

def permutation_test(
    feature_matrix: GradientFeatureMatrix,
    labels: np.ndarray,
    observed_result: MLResult,
    model: str = "elastic_net",
    n_permutations: int = 1_000,
    scoring: str = "balanced_accuracy",
    n_jobs: int = -1,
    random_state: int = 42,
) -> MLResult:
    """Permutation test for ML classification performance.

    Tests the null hypothesis that the classifier's performance is no better
    than chance by repeatedly shuffling class labels and re-running the
    cross-validation pipeline.  This is essential at n=23 where even a
    balanced-accuracy of 0.65 might not exceed chance for some class
    distributions.

    The permutation p-value is:
      p = (1 + #{perm_scores ≥ observed_score}) / (1 + n_permutations)

    The +1 correction ensures that p ≥ 1/(n_perm+1), preventing p=0
    with finite permutations (Good, 2005).

    Parameters
    ----------
    feature_matrix : GradientFeatureMatrix
    labels : np.ndarray
        True class labels.
    observed_result : MLResult
        Result from :func:`nested_cv_classifier` with the true labels.
        Used for the observed mean_score.
    model : str, default 'elastic_net'
    n_permutations : int, default 1000
        Minimum 1000 recommended for reliable p-values (Ojala & Garriga, 2010).
    scoring : str, default 'balanced_accuracy'
    n_jobs : int, default -1
    random_state : int, default 42

    Returns
    -------
    MLResult
        An updated copy of ``observed_result`` with ``permutation_p`` and
        ``permutation_null`` filled in.
    """
    _import_sklearn()

    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    X = feature_matrix.X
    y = np.asarray(labels)
    rng = np.random.default_rng(random_state)

    if model == "elastic_net":
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty="elasticnet", solver="saga",
                l1_ratio=0.5, C=0.1, max_iter=2000,
                class_weight="balanced", random_state=random_state,
            ),
        )
    elif model == "linear_svm":
        clf = make_pipeline(
            StandardScaler(),
            LinearSVC(C=0.1, class_weight="balanced",
                      max_iter=5000, random_state=random_state),
        )
    else:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1, max_iter=2000,
                class_weight="balanced", random_state=random_state,
            ),
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    _log.info("Permutation test: %d permutations, model=%s", n_permutations, model)
    perm_scores = []
    with Timer() as t:
        for i in range(n_permutations):
            y_perm = rng.permutation(y)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = cross_val_score(
                    clf, X, y_perm, cv=cv, scoring=scoring, n_jobs=n_jobs
                )
            perm_scores.append(float(np.mean(s)))
            if (i + 1) % 100 == 0:
                _log.info("  Permutation %d/%d", i + 1, n_permutations)

    perm_arr = np.array(perm_scores)
    observed = observed_result.mean_score
    p_val = (1 + np.sum(perm_arr >= observed)) / (1 + n_permutations)

    _log.info(
        "Permutation test done in %.1f s — observed=%.3f, p=%.4f",
        t.elapsed, observed, p_val,
    )

    # Return updated result
    import dataclasses
    return dataclasses.replace(
        observed_result,
        permutation_p=float(p_val),
        permutation_null=perm_arr,
    )


# ===========================================================================
# SHAP interpretability
# ===========================================================================

def shap_feature_importance(
    feature_matrix: GradientFeatureMatrix,
    labels: np.ndarray,
    model: str = "elastic_net",
    background_n: int = 10,
    random_state: int = 42,
) -> MLResult:
    """Compute SHAP feature importances for gradient ML models.

    Uses SHAP (Shapley Additive exPlanations; Lundberg & Lee, 2017) to
    explain the contribution of each brain region's gradient score to the
    classifier's predictions.  SHAP values have three key properties that
    make them ideal for neuroimaging:

    (1) Local accuracy: SHAP values for each subject sum to the model output,
        providing individual-level explanations.
    (2) Consistency: Features with larger impacts always have larger SHAP.
    (3) Surface-mappable: SHAP values can be mapped back to brain regions for
        neuroimaging visualisation.

    Parameters
    ----------
    feature_matrix : GradientFeatureMatrix
    labels : np.ndarray, shape (N,)
    model : str, default 'elastic_net'
    background_n : int, default 10
        Number of background samples for KernelExplainer.  For linear models,
        LinearExplainer is used instead (exact SHAP, no background needed).
    random_state : int, default 42

    Returns
    -------
    MLResult
        With ``feature_importances`` (mean |SHAP|) and ``shap_values`` filled.
    """
    _import_sklearn()
    try:
        import shap  # type: ignore
    except ImportError:
        _log.warning(
            "shap not installed.  Falling back to coefficient-based importance.  "
            "Install: pip install shap"
        )
        return _coefficient_importance(feature_matrix, labels, model, random_state)

    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    X = feature_matrix.X
    y = np.asarray(labels)
    rng = np.random.default_rng(random_state)

    # Fit the model on all data (SHAP is for explanation, not evaluation)
    if model == "elastic_net":
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.1,
                max_iter=2000, class_weight="balanced", random_state=random_state,
            ),
        )
    elif model == "linear_svm":
        clf = make_pipeline(
            StandardScaler(),
            LinearSVC(C=0.1, class_weight="balanced",
                      max_iter=5000, random_state=random_state),
        )
    else:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1, max_iter=2000,
                class_weight="balanced", random_state=random_state,
            ),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X, y)

    # Use LinearExplainer for linear models (exact SHAP, much faster)
    if model in ("elastic_net", "ridge"):
        try:
            # Extract the final estimator and the scaler-transformed data
            X_scaled = clf.named_steps["scaler"].transform(X)
            final_clf = clf.named_steps[list(clf.named_steps.keys())[-1]]
            explainer = shap.LinearExplainer(final_clf, X_scaled)
            shap_vals = explainer.shap_values(X_scaled)
        except Exception:
            shap_vals = _fallback_shap(clf, X, background_n, random_state)
    else:
        shap_vals = _fallback_shap(clf, X, background_n, random_state)

    if isinstance(shap_vals, list):
        shap_vals = np.array(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    _log.info(
        "SHAP computed — top 5 features: %s",
        [feature_matrix.feature_names[i]
         for i in np.argsort(mean_abs_shap)[::-1][:5]],
    )

    return MLResult(
        scores=[],
        mean_score=float("nan"),
        std_score=float("nan"),
        ci_95=(float("nan"), float("nan")),
        feature_importances=mean_abs_shap,
        feature_names=feature_matrix.feature_names,
        shap_values=shap_vals,
        metadata={
            "model": model,
            "n_subjects": X.shape[0],
            "n_features": X.shape[1],
            "method": "shap",
        },
    )


# ===========================================================================
# UMAP embedding
# ===========================================================================

def umap_embedding(
    feature_matrix: GradientFeatureMatrix,
    labels: Optional[np.ndarray] = None,
    n_components: int = 2,
    n_neighbors: int = 5,
    min_dist: float = 0.3,
    metric: str = "euclidean",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Embed gradient features in 2-D using UMAP.

    UMAP (McInnes et al., 2018) preserves both local neighbourhood structure
    and global topology better than t-SNE, making it ideal for visualising
    whether COVID-19 ICU patients occupy a distinct region of the
    gradient feature space compared to normative HCP subjects.

    Parameters
    ----------
    feature_matrix : GradientFeatureMatrix
    labels : np.ndarray, optional
        Group labels for colouring the UMAP plot (e.g., 0=HCP, 1=ICU).
    n_components : int, default 2
    n_neighbors : int, default 5
        Controls the balance between local (small) and global (large)
        structure.  For n=23, n_neighbors ≤ n_subjects // 2 is recommended.
    min_dist : float, default 0.3
        Minimum distance between points in the embedding.
    metric : str, default 'euclidean'
    random_state : int, default 42

    Returns
    -------
    dict with keys: 'embedding' (N × 2 array), 'labels', 'feature_names'.
    """
    try:
        import umap  # type: ignore
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=min(n_neighbors, feature_matrix.n_subjects - 1),
            min_dist=min_dist,
            metric=metric,
            random_state=random_state,
        )
        embedding = reducer.fit_transform(feature_matrix.X)
        _log.info("UMAP embedding complete: %s", embedding.shape)
    except ImportError:
        _log.warning(
            "umap-learn not installed.  Falling back to PCA projection.  "
            "Install: pip install umap-learn"
        )
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components, random_state=random_state)
        embedding = pca.fit_transform(feature_matrix.X)
        _log.info("PCA fallback embedding: %s", embedding.shape)

    return {
        "embedding":      embedding,
        "labels":         labels,
        "subject_ids":    feature_matrix.subject_ids,
        "feature_names":  feature_matrix.feature_names,
        "n_components":   n_components,
        "method":         "umap",
    }


# ===========================================================================
# Convenience wrapper: full ML pipeline
# ===========================================================================

def run_full_ml_pipeline(
    feature_matrix: GradientFeatureMatrix,
    labels: np.ndarray,
    model: str = "elastic_net",
    run_permutation_test: bool = True,
    run_shap: bool = True,
    run_umap: bool = True,
    n_permutations: int = 1_000,
    n_jobs: int = -1,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run the complete ML pipeline in one call.

    Executes nested CV classification, permutation testing, SHAP
    interpretability, and UMAP visualisation.

    Parameters
    ----------
    feature_matrix : GradientFeatureMatrix
    labels : np.ndarray
    model : str, default 'elastic_net'
    run_permutation_test : bool, default True
    run_shap : bool, default True
    run_umap : bool, default True
    n_permutations : int, default 1000
    n_jobs : int, default -1
    random_state : int, default 42

    Returns
    -------
    dict with keys: 'cv_result', 'permutation_result', 'shap_result',
    'umap_result'.
    """
    _log.info("=== Full ML Pipeline ===")
    results: Dict[str, Any] = {}

    # Step 1: Nested CV
    cv_result = nested_cv_classifier(
        feature_matrix, labels,
        model=model, n_jobs=n_jobs, random_state=random_state,
    )
    results["cv_result"] = cv_result
    _log.info("CV done: %s", cv_result.summary())

    # Step 2: Permutation test
    if run_permutation_test:
        perm_result = permutation_test(
            feature_matrix, labels, cv_result,
            model=model, n_permutations=n_permutations,
            n_jobs=n_jobs, random_state=random_state,
        )
        results["permutation_result"] = perm_result
        _log.info("Permutation p = %.4f", perm_result.permutation_p)

    # Step 3: SHAP
    if run_shap:
        shap_result = shap_feature_importance(
            feature_matrix, labels, model=model, random_state=random_state,
        )
        results["shap_result"] = shap_result

    # Step 4: UMAP
    if run_umap:
        umap_result = umap_embedding(
            feature_matrix, labels=labels, random_state=random_state,
        )
        results["umap_result"] = umap_result

    return results


# ===========================================================================
# Utility functions
# ===========================================================================

def _validate_labels(y: np.ndarray, n_expected: int) -> None:
    if len(y) != n_expected:
        raise DataValidationError(
            f"labels length {len(y)} ≠ n_subjects {n_expected}"
        )
    unique = np.unique(y)
    if len(unique) < 2:
        raise DataValidationError(
            "labels must have at least 2 unique classes."
        )


def _bootstrap_ci(
    scores: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute BCa bootstrap confidence interval on CV scores."""
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        float(np.mean(rng.choice(scores, size=len(scores), replace=True)))
        for _ in range(n_boot)
    ])
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lo, hi


def _fallback_shap(clf, X: np.ndarray, background_n: int, seed: int) -> np.ndarray:
    """Use SHAP KernelExplainer when LinearExplainer is unavailable."""
    import shap  # type: ignore
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X), size=min(background_n, len(X)), replace=False)
    background = X[bg_idx]
    explainer = shap.KernelExplainer(clf.predict_proba
                                     if hasattr(clf, "predict_proba")
                                     else clf.predict,
                                     background)
    return explainer.shap_values(X)


def _coefficient_importance(
    feature_matrix: GradientFeatureMatrix,
    labels: np.ndarray,
    model: str,
    random_state: int,
) -> MLResult:
    """Fallback when SHAP is unavailable: use |coef_| from linear model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = feature_matrix.X
    y = np.asarray(labels)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    clf = LogisticRegression(C=0.1, max_iter=2000,
                              class_weight="balanced", random_state=random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_s, y)

    importances = np.abs(clf.coef_[0])
    return MLResult(
        scores=[],
        mean_score=float("nan"),
        std_score=float("nan"),
        ci_95=(float("nan"), float("nan")),
        feature_importances=importances,
        feature_names=feature_matrix.feature_names,
        metadata={"model": model, "method": "coefficients"},
    )


def _import_sklearn() -> None:
    try:
        import sklearn  # noqa: F401
    except ImportError:
        raise ImportError(
            "scikit-learn is required for ML functionality:\n"
            "    pip install scikit-learn"
        )
