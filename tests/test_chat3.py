"""
tests/test_chat3.py
===================
Unit and integration tests for the BayBrainGrads Chat-3 modules:
    baybraingrads.graph        — graph-theoretic metrics (BCTpy wrappers)
    baybraingrads.ml           — nested-CV, elastic-net, SHAP, UMAP
    baybraingrads.hippocampal  — hippocampal surface gradient analysis

All tests are designed to run without requiring GPU, pyvista, or actual
HippUnfold output data.  Heavy or optional-dep tests are marked with
``@pytest.mark.slow`` or skip-guarded.

Run fast subset (no slow MCMC / no GPU):
    pytest tests/test_chat3.py -v -m "not slow and not gpu"

Run all tests including slow:
    pytest tests/test_chat3.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Reusable guard: skip when optional dep is missing
# ---------------------------------------------------------------------------

def _skip_if_missing(package_name: str):
    import importlib
    return pytest.mark.skipif(
        importlib.util.find_spec(package_name) is None,
        reason=f"{package_name} not installed",
    )


# ===========================================================================
# ── GRAPH MODULE ─────────────────────────────────────────────────────────--
# ===========================================================================

class TestParticipationCoefficient:
    """Tests for participation_coefficient()."""

    def _make_matrix(self, n: int = 50, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        m = np.abs(rng.random((n, n)))
        m = (m + m.T) / 2
        np.fill_diagonal(m, 0)
        return m

    def test_output_shape(self, stub_parc):
        import baybraingrads.graph as graph
        m = self._make_matrix(n=stub_parc.n_parcels)
        pc = graph.participation_coefficient(m, stub_parc.network_assignments)
        assert pc.shape == (stub_parc.n_parcels,)

    def test_values_in_0_1(self, stub_parc):
        import baybraingrads.graph as graph
        m = self._make_matrix(n=stub_parc.n_parcels)
        pc = graph.participation_coefficient(m, stub_parc.network_assignments)
        assert np.all(pc >= 0.0)
        assert np.all(pc <= 1.0)

    def test_all_same_network_gives_zero(self):
        """A node whose all connections stay within its own network has PC = 0."""
        import baybraingrads.graph as graph
        # Block-diagonal matrix: no between-network connections
        m = np.block([
            [np.ones((5, 5)), np.zeros((5, 5))],
            [np.zeros((5, 5)), np.ones((5, 5))],
        ])
        np.fill_diagonal(m, 0)
        labels = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
        pc = graph.participation_coefficient(m, labels)
        # Nodes in network 1 have all connections in network 1 → PC = 0
        assert np.allclose(pc[:5], 0.0, atol=1e-6)

    def test_accepts_connectivity_data(self, synthetic_cohort):
        import baybraingrads.graph as graph
        d  = synthetic_cohort
        pc = graph.participation_coefficient(
            d["icu_fc"][0], d["parc"].network_assignments
        )
        assert pc.shape == (d["N_P"],)


class TestModuleDegreeZScore:

    def test_output_shape(self, stub_parc):
        import baybraingrads.graph as graph
        rng = np.random.default_rng(1)
        m   = rng.random((stub_parc.n_parcels, stub_parc.n_parcels))
        m   = (m + m.T) / 2
        np.fill_diagonal(m, 0)
        mdz = graph.module_degree_zscore(m, stub_parc.network_assignments)
        assert mdz.shape == (stub_parc.n_parcels,)

    def test_finite_values(self, stub_parc):
        import baybraingrads.graph as graph
        rng = np.random.default_rng(2)
        m   = rng.random((stub_parc.n_parcels, stub_parc.n_parcels))
        m   = (m + m.T) / 2
        np.fill_diagonal(m, 0)
        mdz = graph.module_degree_zscore(m, stub_parc.network_assignments)
        assert np.all(np.isfinite(mdz))


class TestGlobalLocalEfficiency:

    def _binary_ring(self, n: int = 10) -> np.ndarray:
        """Ring graph: each node connects to its two nearest neighbours."""
        m = np.zeros((n, n))
        for i in range(n):
            m[i, (i + 1) % n] = 1
            m[i, (i - 1) % n] = 1
        return m

    def test_global_efficiency_range(self):
        import baybraingrads.graph as graph
        m  = self._binary_ring(n=10)
        ge = graph.global_efficiency(m)
        assert 0.0 < ge <= 1.0

    def test_local_efficiency_shape(self):
        import baybraingrads.graph as graph
        m  = self._binary_ring(n=10)
        le = graph.local_efficiency(m)
        assert le.shape == (10,)
        assert np.all(le >= 0.0)
        assert np.all(le <= 1.0)

    def test_complete_graph_has_max_efficiency(self):
        """A fully connected graph should have global efficiency = 1.0."""
        import baybraingrads.graph as graph
        n = 8
        m = np.ones((n, n)) - np.eye(n)
        ge = graph.global_efficiency(m)
        assert np.isclose(ge, 1.0, atol=1e-6)


class TestClusteringCoefficient:

    def test_output_shape(self, stub_parc):
        import baybraingrads.graph as graph
        rng = np.random.default_rng(3)
        m   = (rng.random((stub_parc.n_parcels, stub_parc.n_parcels)) > 0.5).astype(float)
        m   = np.triu(m, 1)
        m   = m + m.T
        cc  = graph.clustering_coefficient(m)
        assert cc.shape == (stub_parc.n_parcels,)
        assert np.all(cc >= 0.0)
        assert np.all(cc <= 1.0)


class TestGraphMetricsBatch:
    """Test the batch interface that processes a list of subjects."""

    def test_batch_output_keys(self, synthetic_cohort):
        import baybraingrads.graph as graph
        d   = synthetic_cohort
        res = graph.compute_graph_metrics_batch(
            d["icu_fc"], d["parc"].network_assignments
        )
        assert len(res) == d["N_I"]
        for r in res:
            assert hasattr(r, "participation_coefficient")
            assert hasattr(r, "global_efficiency")
            assert r.participation_coefficient.shape == (d["N_P"],)

    def test_graph_metrics_dataframe(self, synthetic_cohort):
        import baybraingrads.graph as graph
        d   = synthetic_cohort
        res = graph.compute_graph_metrics_batch(
            d["icu_fc"][:3], d["parc"].network_assignments
        )
        df  = graph.graph_metrics_to_dataframe(res)
        assert len(df) == 3
        assert "global_efficiency" in df.columns


# ===========================================================================
# ── ML MODULE ────────────────────────────────────────────────────────────--
# ===========================================================================

class TestNestedCVRegression:
    """Tests for nested_cv_regression() — does not require a GPU."""

    def _make_xy(self, n: int = 23, p: int = 50, seed: int = 7) -> tuple:
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, p))
        y = X[:, 0] + 0.3 * rng.standard_normal(n)   # y driven by feature 0
        return X, y

    @_skip_if_missing("sklearn")
    def test_output_keys(self):
        import baybraingrads.ml as ml
        X, y  = self._make_xy()
        result = ml.nested_cv_regression(X, y, outer_cv=3, inner_cv=3, n_jobs=1)
        for key in ("r2_scores", "mse_scores", "mean_r2", "std_r2",
                    "best_params", "permutation_p"):
            assert key in result.__dict__ or hasattr(result, key), f"Missing: {key}"

    @_skip_if_missing("sklearn")
    def test_r2_finite(self):
        import baybraingrads.ml as ml
        X, y  = self._make_xy()
        result = ml.nested_cv_regression(X, y, outer_cv=3, inner_cv=3, n_jobs=1)
        assert np.all(np.isfinite(result.r2_scores))

    @_skip_if_missing("sklearn")
    def test_permutation_p_in_0_1(self):
        import baybraingrads.ml as ml
        X, y  = self._make_xy()
        result = ml.nested_cv_regression(
            X, y, outer_cv=3, inner_cv=3, n_perm=20, n_jobs=1
        )
        assert 0.0 <= result.permutation_p <= 1.0


class TestNestedCVClassification:

    def _make_xy_clf(self, n: int = 20, p: int = 30, seed: int = 5) -> tuple:
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, p))
        # Two balanced classes separable by first feature
        y = (X[:, 0] > 0).astype(int)
        return X, y

    @_skip_if_missing("sklearn")
    def test_roc_auc_in_0_1(self):
        import baybraingrads.ml as ml
        X, y  = self._make_xy_clf()
        result = ml.nested_cv_classification(X, y, outer_cv=3, inner_cv=3, n_jobs=1)
        assert 0.0 <= result.mean_roc_auc <= 1.0

    @_skip_if_missing("sklearn")
    def test_confusion_matrix_shape(self):
        import baybraingrads.ml as ml
        X, y  = self._make_xy_clf()
        result = ml.nested_cv_classification(X, y, outer_cv=3, inner_cv=3, n_jobs=1)
        assert result.confusion_matrix.shape == (2, 2)


class TestElasticNet:

    @_skip_if_missing("sklearn")
    def test_predict_shape(self):
        import baybraingrads.ml as ml
        rng  = np.random.default_rng(11)
        X, y = rng.standard_normal((23, 50)), rng.standard_normal(23)
        model = ml.elastic_net_gradient_predictor(X, y)
        preds = model.predict(X)
        assert preds.shape == (23,)

    @_skip_if_missing("sklearn")
    def test_feature_importance_shape(self):
        import baybraingrads.ml as ml
        rng  = np.random.default_rng(12)
        X, y = rng.standard_normal((23, 50)), rng.standard_normal(23)
        model = ml.elastic_net_gradient_predictor(X, y)
        imp   = model.feature_importances_
        assert imp.shape == (50,)


class TestSHAP:

    @_skip_if_missing("shap")
    @_skip_if_missing("sklearn")
    def test_shap_values_shape(self):
        import baybraingrads.ml as ml
        rng  = np.random.default_rng(13)
        X    = rng.standard_normal((20, 30))
        y    = X[:, 0] + 0.2 * rng.standard_normal(20)
        res  = ml.shap_gradient_importance(X, y, n_jobs=1)
        # SHAP values should be (n_samples, n_features)
        assert res.shap_values.shape == (20, 30)

    @_skip_if_missing("shap")
    @_skip_if_missing("sklearn")
    def test_mean_abs_shap_positive(self):
        import baybraingrads.ml as ml
        rng  = np.random.default_rng(14)
        X    = rng.standard_normal((20, 30))
        y    = X[:, 0] + 0.2 * rng.standard_normal(20)
        res  = ml.shap_gradient_importance(X, y, n_jobs=1)
        assert np.all(res.mean_abs_shap >= 0.0)
        assert res.mean_abs_shap.shape == (30,)


class TestUMAP:

    @_skip_if_missing("umap")
    def test_embedding_shape_2d(self):
        import baybraingrads.ml as ml
        rng = np.random.default_rng(15)
        X   = rng.standard_normal((23, 50))
        emb = ml.umap_gradient_embedding(X, n_components=2, random_state=0)
        assert emb.shape == (23, 2)

    @_skip_if_missing("umap")
    def test_embedding_finite(self):
        import baybraingrads.ml as ml
        rng = np.random.default_rng(16)
        X   = rng.standard_normal((23, 50))
        emb = ml.umap_gradient_embedding(X, n_components=2, random_state=0)
        assert np.all(np.isfinite(emb))


# ===========================================================================
# ── HIPPOCAMPAL MODULE ────────────────────────────────────────────────────
# ===========================================================================

class TestHippocampalGradientComputation:
    """
    Tests for hippocampal gradient computation that do not require actual
    HippUnfold output (i.e. they use synthetic surface data).
    """

    def _make_hc_fc(self, n_hc_vertices: int = 100, n_cortical: int = 50,
                    seed: int = 0) -> np.ndarray:
        """Synthetic hippocampal-to-cortical FC matrix (n_hc × n_cortical)."""
        rng = np.random.default_rng(seed)
        m   = rng.standard_normal((n_hc_vertices, n_cortical))
        return m

    def test_compute_hc_gradients_output_shape(self):
        import baybraingrads.hippocampal as hipp
        hc_fc = self._make_hc_fc(n_hc_vertices=100, n_cortical=50)
        res   = hipp.compute_hippocampal_gradients(hc_fc, n_components=2)
        assert res.gradients.shape == (100, 2)

    def test_compute_hc_gradients_lambdas(self):
        import baybraingrads.hippocampal as hipp
        hc_fc = self._make_hc_fc()
        res   = hipp.compute_hippocampal_gradients(hc_fc, n_components=2)
        assert len(res.lambdas) == 2
        assert np.all(res.lambdas >= 0)

    def test_alignment_output_shape(self, synthetic_cohort):
        """align_hippocampal_to_cortical() should return a GradientResult with
        the same number of vertices as the hippocampal gradient input."""
        import baybraingrads.hippocampal as hipp
        hc_fc = self._make_hc_fc(n_hc_vertices=80, n_cortical=50)
        hc_gr = hipp.compute_hippocampal_gradients(hc_fc, n_components=2)
        ct_gr = synthetic_cohort["group_grad"]

        aligned = hipp.align_hippocampal_to_cortical(
            hc_gr, ct_gr, strategy="sequential"
        )
        assert aligned.gradients.shape == (80, 2)

    def test_bridge_correlation_shape(self, synthetic_cohort):
        """compute_hc_cortical_similarity() returns Spearman r values,
        one per cortical gradient component."""
        import baybraingrads.hippocampal as hipp
        hc_fc = self._make_hc_fc(n_hc_vertices=80, n_cortical=50)
        hc_gr = hipp.compute_hippocampal_gradients(hc_fc, n_components=2)
        ct_gr = synthetic_cohort["group_grad"]

        sim = hipp.compute_hc_cortical_similarity(hc_gr, ct_gr)
        # Should return one Spearman r per cortical gradient component
        assert sim.shape[0] == ct_gr.n_components

    def test_invalid_strategy_raises(self, synthetic_cohort):
        import baybraingrads.hippocampal as hipp
        from baybraingrads.utils import DataValidationError
        hc_fc = self._make_hc_fc()
        hc_gr = hipp.compute_hippocampal_gradients(hc_fc, n_components=2)
        ct_gr = synthetic_cohort["group_grad"]
        with pytest.raises((DataValidationError, ValueError)):
            hipp.align_hippocampal_to_cortical(hc_gr, ct_gr, strategy="invalid")


class TestHippocampalBatchAnalysis:

    def test_batch_returns_one_result_per_subject(self, synthetic_cohort):
        import baybraingrads.hippocampal as hipp
        N = 4
        n_hc, n_ctx = 80, synthetic_cohort["N_P"]
        hc_fc_list = [
            np.random.default_rng(i).standard_normal((n_hc, n_ctx))
            for i in range(N)
        ]
        results = hipp.compute_hippocampal_gradients_batch(hc_fc_list, n_components=2)
        assert len(results) == N

    def test_batch_gradient_shapes_consistent(self, synthetic_cohort):
        import baybraingrads.hippocampal as hipp
        N = 3
        n_hc, n_ctx = 60, synthetic_cohort["N_P"]
        hc_fc_list = [
            np.random.default_rng(i + 10).standard_normal((n_hc, n_ctx))
            for i in range(N)
        ]
        results = hipp.compute_hippocampal_gradients_batch(hc_fc_list, n_components=2)
        for r in results:
            assert r.gradients.shape == (n_hc, 2)


# ===========================================================================
# ── Integration: Graph + Normative ────────────────────────────────────────
# ===========================================================================

@pytest.mark.integration
class TestGraphNormativeIntegration:
    """
    End-to-end test: compute graph metrics for ICU subjects, then compute
    normative deviations of those metrics against the control group.

    This tests that the output of graph.compute_graph_metrics_batch() can
    be fed directly into normative.compute_z_scores() — validating the
    pipeline-composability design principle.
    """

    def test_graph_metrics_feed_into_normative(self, synthetic_cohort):
        import baybraingrads.graph as graph
        import baybraingrads.normative as norm

        d = synthetic_cohort

        # 1. Compute graph metrics for ICU and control groups
        icu_metrics  = graph.compute_graph_metrics_batch(
            d["icu_fc"], d["parc"].network_assignments
        )
        ctrl_metrics = graph.compute_graph_metrics_batch(
            d["ctrl_fc"], d["parc"].network_assignments
        )

        # 2. Extract global efficiency as a parcel-summary scalar per subject
        icu_ge  = np.array([m.global_efficiency for m in icu_metrics])   # (N_I,)
        ctrl_ge = np.array([m.global_efficiency for m in ctrl_metrics])  # (N_C,)

        # 3. Use the control distribution as the normative reference
        mu_ref = np.array([ctrl_ge.mean()])
        sd_ref = np.array([ctrl_ge.std() + 1e-6])

        # 4. Compute z-scores for the ICU group
        z_res = norm.compute_z_scores(
            icu_ge[:, np.newaxis],   # shape (N_I, 1)
            mu_ref, sd_ref,
        )
        assert z_res.z_scores.shape  == (d["N_I"], 1)
        assert np.all(np.isfinite(z_res.z_scores))
