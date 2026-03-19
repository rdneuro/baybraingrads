"""
tests/test_chat1.py
===================
Unit and integration tests for the Chat-1 modules of BayBrainGrads:
utils, io, parcellation, gradients, metrics, null_models.

All tests run without BrainSpace or other heavy dependencies — they mock or
skip those code paths appropriately — so the test suite can run in a plain
NumPy/SciPy environment (e.g., on CI without a neuroimaging stack).

Run with:
    pytest tests/test_chat1.py -v
"""

import numpy as np
import pytest

# ── utils ────────────────────────────────────────────────────────────────────
from baybraingrads.utils import (
    ConnectivityData,
    DataValidationError,
    GradientResult,
    NullDistribution,
    cohens_d,
    fisher_z,
    fisher_z_inv,
)


class TestConnectivityData:
    def _make(self, P=10):
        m = np.random.rand(P, P)
        m = (m + m.T) / 2
        np.fill_diagonal(m, 0)
        return m

    def test_basic_creation(self):
        m  = self._make()
        cd = ConnectivityData(matrix=m, kind="FC")
        assert cd.n_parcels == 10

    def test_sc_kind(self):
        m  = self._make()
        cd = ConnectivityData(matrix=m, kind="SC")
        assert cd.kind == "SC"

    def test_rejects_non_square(self):
        with pytest.raises(DataValidationError):
            ConnectivityData(matrix=np.zeros((5, 6)), kind="FC")

    def test_rejects_unknown_kind(self):
        with pytest.raises(DataValidationError):
            ConnectivityData(matrix=self._make(), kind="XY")

    def test_symmetrises_asymmetric(self):
        m = np.random.rand(8, 8)   # NOT symmetric
        with pytest.warns(UserWarning, match="symmetric"):
            cd = ConnectivityData(matrix=m, kind="FC")
        assert np.allclose(cd.matrix, cd.matrix.T)


class TestFisherZ:
    def test_roundtrip(self):
        r = np.array([0.3, -0.5, 0.8])
        assert np.allclose(fisher_z_inv(fisher_z(r)), r, atol=1e-6)

    def test_clips_near_unity(self):
        z = fisher_z(np.array([1.0, -1.0]))
        assert np.all(np.isfinite(z))


class TestCohensD:
    def test_positive_d(self):
        a = np.array([2.0, 3.0, 4.0])
        b = np.array([0.0, 1.0, 2.0])
        assert cohens_d(a, b) > 0

    def test_zero_std(self):
        a = np.ones(5)
        b = np.ones(5)
        assert cohens_d(a, b) == 0.0


# ── io ───────────────────────────────────────────────────────────────────────
import os, tempfile
from baybraingrads.io import (
    load_connectivity,
    save_connectivity,
    stack_connectivity,
    load_gradient_result,
    save_gradient_result,
)


class TestConnectivityIO:
    def _cd(self, P=12):
        m = np.eye(P) * 0 + np.random.rand(P, P) * 0.3
        m = (m + m.T) / 2
        np.fill_diagonal(m, 0)
        return ConnectivityData(matrix=m, kind="FC", subject_id="sub-01")

    def test_save_and_reload_npz(self):
        cd = self._cd()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "test")
            saved = save_connectivity(cd, path)
            loaded = load_connectivity(saved, kind="FC",
                                       fisher_transform=False)
        assert loaded.n_parcels == cd.n_parcels
        assert np.allclose(loaded.matrix, cd.matrix, atol=1e-5)

    def test_overwrite_protection(self):
        cd = self._cd()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "test")
            save_connectivity(cd, path)
            with pytest.raises(FileExistsError):
                save_connectivity(cd, path, overwrite=False)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_connectivity("/nonexistent/path.npz", kind="FC")


class TestStackConnectivity:
    def _batch(self, N=5, P=20):
        out = []
        for i in range(N):
            m = np.random.rand(P, P)
            m = (m + m.T) / 2
            np.fill_diagonal(m, 0)
            out.append(ConnectivityData(matrix=m, kind="FC", subject_id=f"sub-{i}"))
        return out

    def test_stack_shape(self):
        batch  = self._batch(N=5, P=20)
        mean_  = stack_connectivity(batch)
        assert mean_.matrix.shape == (20, 20)
        assert mean_.subject_id == "group_mean"

    def test_diagonal_is_zero(self):
        batch = self._batch()
        mean_ = stack_connectivity(batch)
        assert np.allclose(np.diag(mean_.matrix), 0.0)


class TestGradientResultIO:
    def _gr(self, P=15, K=3):
        g = np.random.rand(P, K)
        l = np.array([0.4, 0.2, 0.1])
        return GradientResult(
            gradients=g, lambdas=l, n_components=K,
            alignment="hcp_template", kernel="normalized_angle",
            approach="dm", sparsity=0.1, subject_id="sub-01",
        )

    def test_save_and_load(self):
        gr = self._gr()
        with tempfile.TemporaryDirectory() as td:
            save_gradient_result(gr, td, overwrite=True)
            loaded = load_gradient_result(td)
        assert loaded.n_parcels == gr.n_parcels
        assert np.allclose(loaded.gradients, gr.gradients)
        assert loaded.alignment == gr.alignment


# ── parcellation ─────────────────────────────────────────────────────────────
from baybraingrads.parcellation import (
    load_schaefer,
    apply_parcellation_to_surface,
    parcellate_timeseries,
    network_summary_table,
    YEO7_NAMES,
)


class TestParcellation:
    def test_builtin_schaefer200(self):
        # The built-in table always works without extra installs
        parc = load_schaefer(200, 7)
        assert parc.n_parcels == 200
        assert parc.n_networks == 7
        assert set(parc.unique_networks) == set(YEO7_NAMES)

    def test_network_mask(self):
        parc = load_schaefer(200, 7)
        dmn_mask = parc.network_mask("DMN")
        assert dmn_mask.dtype == bool
        assert dmn_mask.sum() > 0

    def test_hemisphere_split(self):
        parc = load_schaefer(200, 7)
        arr  = np.arange(200, dtype=float)
        lh, rh = parc.split_hemispheres(arr)
        assert len(lh) + len(rh) == 200

    def test_network_summary_table(self):
        parc  = load_schaefer(200, 7)
        table = network_summary_table(parc)
        assert "n_total" in table.columns
        assert table["n_total"].sum() == 200

    def test_apply_parcellation_mean(self):
        labels = np.array([1, 1, 2, 2, 3])
        data   = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
        out    = apply_parcellation_to_surface(labels, data)
        assert np.allclose(out, [2.0, 6.0, 9.0])

    def test_parcellate_timeseries_shape(self):
        P, T   = 10, 200
        labels = np.repeat(np.arange(1, 6), 2)  # 5 parcels, 2 vertices each
        ts     = np.random.rand(10, T)
        out    = parcellate_timeseries(ts, labels)
        assert out.shape == (5, T)


# ── metrics ──────────────────────────────────────────────────────────────────
from baybraingrads.metrics import (
    network_metrics,
    hierarchy_index,
    cohort_hierarchy_indices,
)


def _make_gradient_result(P=200, K=3):
    parc = load_schaefer(200, 7)
    g    = np.random.rand(P, K)
    # Assign a rough unimodal→transmodal ordering to G1
    for j, net in enumerate(YEO7_NAMES):
        idx = parc.network_indices(net)
        g[idx, 0] = j / 6.0 + np.random.rand(len(idx)) * 0.05
    l = np.array([0.4, 0.2, 0.1])
    return GradientResult(
        gradients=g, lambdas=l, n_components=K,
        alignment="hcp_template", kernel="normalized_angle",
        approach="dm", sparsity=0.1,
    )


class TestMetrics:
    def test_eccentricity_shape(self):
        parc  = load_schaefer(200, 7)
        gr    = _make_gradient_result()
        m     = network_metrics(gr, parc)
        assert m.eccentricity.shape == (200,)

    def test_within_dispersion_keys(self):
        parc  = load_schaefer(200, 7)
        gr    = _make_gradient_result()
        m     = network_metrics(gr, parc)
        assert set(m.within_network_dispersion.keys()) == set(YEO7_NAMES)

    def test_gradient_range_positive(self):
        parc  = load_schaefer(200, 7)
        gr    = _make_gradient_result()
        m     = network_metrics(gr, parc)
        assert np.all(m.gradient_range >= 0)

    def test_hierarchy_index_range(self):
        parc = load_schaefer(200, 7)
        gr   = _make_gradient_result()
        rho  = hierarchy_index(gr, parc)
        assert -1.0 <= rho <= 1.0


# ── null_models ───────────────────────────────────────────────────────────────
from baybraingrads.null_models import (
    spin_test,
    moran_spectral_randomisation,
    permutation_test_correlation,
    NullDistribution,
)


class TestNullModels:
    def _setup(self):
        parc      = load_schaefer(200, 7)
        brain_map = np.random.rand(200)
        target    = np.random.rand(200)
        return parc, brain_map, target

    def test_spin_test_runs(self):
        parc, bm, tm = self._setup()
        result = spin_test(bm, tm, parc, n_perm=100, random_state=0)
        assert "r_obs" in result
        assert 0.0 <= result["p_value"] <= 1.0

    def test_msr_runs(self):
        parc, bm, _ = self._setup()
        null = moran_spectral_randomisation(bm, parc, n_perm=50, random_state=0)
        assert null.surrogate_maps.shape == (50, 200)

    def test_p_value_method(self):
        surr = np.random.rand(1000, 200)
        null = NullDistribution(
            surrogate_maps=surr, method="spin", n_perm=1000, seed=0
        )
        obs  = np.random.rand(200)
        p    = null.p_value(obs, alternative="two-sided")
        assert p.shape == (200,)
        assert np.all((p >= 0) & (p <= 1))

    def test_permutation_test_scalar(self):
        x = np.random.rand(23)
        y = x + np.random.rand(23) * 0.3
        result = permutation_test_correlation(x, y, n_perm=500)
        assert 0.0 <= result["p_value"] <= 1.0
        assert abs(result["r_obs"]) <= 1.0


# ── Integration: full mini-pipeline ──────────────────────────────────────────
class TestIntegration:
    """A short end-to-end smoke test that does not require BrainSpace."""

    def test_metrics_without_gradient_computation(self):
        """Use a hand-crafted GradientResult to test everything downstream."""
        parc = load_schaefer(200, 7)
        gr   = _make_gradient_result()
        m    = network_metrics(gr, parc)
        hi   = hierarchy_index(gr, parc)
        assert m.eccentricity.shape == (200,)
        assert isinstance(hi, float)

    def test_null_model_on_eccentricity(self):
        parc = load_schaefer(200, 7)
        gr   = _make_gradient_result()
        m    = network_metrics(gr, parc)
        ecc  = m.eccentricity
        null = moran_spectral_randomisation(ecc, parc, n_perm=50, random_state=7)
        assert null.surrogate_maps.shape == (50, 200)
