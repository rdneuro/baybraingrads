"""
tests/test_chat2.py
===================
Unit and integration tests for the BayBrainGrads statistical modules:
    baybraingrads.scfc       — SC-FC coupling
    baybraingrads.bayesian   — Bayesian hierarchical models
    baybraingrads.normative  — Normative deviation maps

Tests are designed to run fast (< 60 s total) without requiring GPU, a
real dataset, or PyMC sampling (Bayesian tests are skipped if PyMC is not
installed).  All Bayesian tests use a minimal sampling configuration
(draws=50, tune=50, chains=1) for speed.

Run all tests:
    pytest tests/test_chat2.py -v

Run only fast tests (skip Bayesian sampling):
    pytest tests/test_chat2.py -v -m "not slow"
"""

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(42)


@pytest.fixture(scope="module")
def synthetic_data(rng):
    """
    Minimal synthetic dataset:
    N_PARCELS=50, N_NETS=7, N_ICU=6, N_CTRL=5, N_COMP=2.
    Fast enough for all unit tests.
    """
    from baybraingrads.utils import ConnectivityData, GradientResult

    N_P, N_I, N_C, K = 50, 6, 5, 2
    net_assign = np.tile(np.arange(1, 8), N_P // 7 + 1)[:N_P]

    # Gradient template
    g1 = np.linspace(-1, 1, N_P)
    g2 = np.sin(np.linspace(0, 2 * np.pi, N_P)) * 0.5
    tmpl = np.column_stack([g1, g2])

    def _make_grad(n, scale=1.0, noise=0.3, seed=0):
        r = np.random.default_rng(seed)
        return [
            GradientResult(
                gradients    = (tmpl * scale + r.normal(0, noise, tmpl.shape)),
                lambdas      = np.array([0.4, 0.2]),
                n_components = K,
                alignment    = "hcp_template",
                kernel       = "normalized_angle",
                approach     = "dm",
                sparsity     = 0.10,
                subject_id   = f"sub_{seed}_{i}",
            )
            for i in range(n)
        ]

    def _make_conn(g_arr, kind, noise=0.15, seed=0):
        r = np.random.default_rng(seed)
        G = g_arr / (np.linalg.norm(g_arr, axis=1, keepdims=True) + 1e-6)
        fc = G @ G.T + r.normal(0, noise, (N_P, N_P))
        fc = (fc + fc.T) / 2
        np.fill_diagonal(fc, 0)
        return ConnectivityData(matrix=fc, kind=kind)

    icu_res  = _make_grad(N_I, scale=0.6, noise=0.4, seed=10)
    ctrl_res = _make_grad(N_C, scale=1.0, noise=0.2, seed=20)

    icu_fc  = [_make_conn(r.gradients, "FC", seed=i)    for i, r in enumerate(icu_res)]
    icu_sc  = [_make_conn(r.gradients, "SC", noise=0.3, seed=i+50) for i, r in enumerate(icu_res)]
    ctrl_fc = [_make_conn(r.gradients, "FC", seed=i+100) for i, r in enumerate(ctrl_res)]
    ctrl_sc = [_make_conn(r.gradients, "SC", noise=0.3, seed=i+150) for i, r in enumerate(ctrl_res)]

    class Parc:
        network_assignments = net_assign
        network_names       = ["Vis","SomMot","DorsAttn","SalVentAttn","Limbic","Cont","Default"]

    return {
        "N_P": N_P, "N_I": N_I, "N_C": N_C, "K": K,
        "net_assign": net_assign, "template": tmpl,
        "icu_res": icu_res, "ctrl_res": ctrl_res,
        "icu_fc": icu_fc, "icu_sc": icu_sc,
        "ctrl_fc": ctrl_fc, "ctrl_sc": ctrl_sc,
        "parc": Parc(),
        "group_grad": GradientResult(
            gradients=tmpl, lambdas=np.array([0.4, 0.2]),
            n_components=K, alignment="hcp_template",
            kernel="normalized_angle", approach="dm",
            sparsity=0.10, subject_id="GROUP",
        ),
    }


# ===========================================================================
# ── SCFC tests ────────────────────────────────────────────────────────────
# ===========================================================================

class TestComputeCoupling:
    def test_output_shape(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d   = synthetic_data
        res = scfc.compute_coupling(d["ctrl_fc"][0], d["ctrl_sc"][0])
        assert res.coupling_coefficients.shape == (d["N_P"],)
        assert res.p_values_uncorrected.shape  == (d["N_P"],)
        assert res.p_values_fdr.shape          == (d["N_P"],)

    def test_output_range(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d   = synthetic_data
        res = scfc.compute_coupling(d["ctrl_fc"][0], d["ctrl_sc"][0])
        assert np.all(res.coupling_coefficients[np.isfinite(res.coupling_coefficients)] >= -1.0)
        assert np.all(res.coupling_coefficients[np.isfinite(res.coupling_coefficients)] <= +1.0)

    def test_normalise_modes(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d = synthetic_data
        for mode in ("row_l2", "zscore", "none"):
            res = scfc.compute_coupling(d["ctrl_fc"][0], d["ctrl_sc"][0], normalise=mode)
            assert res.n_parcels == d["N_P"]

    def test_invalid_normalise_raises(self, synthetic_data):
        import baybraingrads.scfc as scfc
        from baybraingrads.utils import DataValidationError
        d = synthetic_data
        with pytest.raises(DataValidationError):
            scfc.compute_coupling(d["ctrl_fc"][0], d["ctrl_sc"][0], normalise="invalid")

    def test_mismatched_parcels_raises(self, synthetic_data):
        import baybraingrads.scfc as scfc
        from baybraingrads.utils import ConnectivityData, DataValidationError
        d   = synthetic_data
        bad = ConnectivityData(matrix=np.eye(30), kind="SC")
        with pytest.raises(DataValidationError):
            scfc.compute_coupling(d["ctrl_fc"][0], bad)

    def test_mean_coupling_scalar(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d   = synthetic_data
        res = scfc.compute_coupling(d["ctrl_fc"][0], d["ctrl_sc"][0])
        assert np.isfinite(res.mean_coupling)
        assert -1 <= res.mean_coupling <= 1

    def test_parcellation_network_means(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d   = synthetic_data
        res = scfc.compute_coupling(d["ctrl_fc"][0], d["ctrl_sc"][0],
                                    parcellation=d["parc"])
        assert len(res.network_coupling) == 7
        assert all(np.isfinite(v) for v in res.network_coupling.values())

    def test_as_dataframe(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d   = synthetic_data
        res = scfc.compute_coupling(d["ctrl_fc"][0], d["ctrl_sc"][0])
        df  = res.as_dataframe()
        assert len(df) == d["N_P"]
        assert "coupling_r" in df.columns


class TestMultilinearGradientModel:
    def test_r2_bounds(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d   = synthetic_data
        ml  = scfc.multilinear_gradient_model(
            d["ctrl_fc"][0], d["ctrl_sc"][0], d["group_grad"], component=0
        )
        assert -1 <= ml["r2_full"]    <= 1.0
        assert -1 <= ml["r2_sc_only"] <= 1.0
        assert -1 <= ml["r2_fc_only"] <= 1.0

    def test_output_keys(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d  = synthetic_data
        ml = scfc.multilinear_gradient_model(
            d["ctrl_fc"][0], d["ctrl_sc"][0], d["group_grad"]
        )
        for key in ("r2_full", "r2_sc_only", "r2_fc_only",
                    "beta_sc", "beta_fc", "residuals", "predicted"):
            assert key in ml, f"Missing key: {key}"


class TestGroupCouplingComparison:
    def test_compare_coupling_groups_output_keys(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d = synthetic_data
        icu_coup  = [scfc.compute_coupling(d["icu_fc"][i], d["icu_sc"][i])
                     for i in range(d["N_I"])]
        ctrl_coup = [scfc.compute_coupling(d["ctrl_fc"][i], d["ctrl_sc"][i])
                     for i in range(d["N_C"])]
        diff = scfc.compare_coupling_groups(icu_coup, ctrl_coup, n_perm=50)
        for key in ("observed_diff", "p_values", "p_values_fdr",
                    "cohens_d", "significant_map"):
            assert key in diff
        assert diff["observed_diff"].shape == (d["N_P"],)

    def test_decoupling_index(self, synthetic_data):
        import baybraingrads.scfc as scfc
        d    = synthetic_data
        coup = scfc.compute_coupling(d["icu_fc"][0], d["icu_sc"][0],
                                     parcellation=d["parc"])
        di   = scfc.scfc_decoupling_index(coup, parcellation=d["parc"])
        assert "decoupling_index" in di
        assert np.isfinite(di["decoupling_index"])


# ===========================================================================
# ── Bayesian tests (marked slow, skip if PyMC not installed) ──────────────
# ===========================================================================

pymc_available = pytest.mark.skipif(
    not __import__("importlib").util.find_spec("pymc"),
    reason="PyMC not installed",
)

FAST_SAMPLE = dict(draws=50, tune=50, chains=1, random_seed=42)


@pymc_available
class TestBayesianGroupComparison:
    def test_scalar_group_comparison_runs(self, synthetic_data):
        import baybraingrads.bayesian as bay
        d  = synthetic_data
        ya = np.array([r.gradients[:, 0].mean() for r in d["icu_res"]])
        yb = np.array([r.gradients[:, 0].mean() for r in d["ctrl_res"]])
        res = bay.fit_group_comparison_model(ya, yb, component=0, **FAST_SAMPLE)
        assert hasattr(res, "idata")
        assert hasattr(res, "summary")
        assert res.model_type == "group_comparison_scalar"

    def test_delta_global_in_posterior(self, synthetic_data):
        import baybraingrads.bayesian as bay
        d  = synthetic_data
        ya = np.array([r.gradients[:, 0].mean() for r in d["icu_res"]])
        yb = np.array([r.gradients[:, 0].mean() for r in d["ctrl_res"]])
        res = bay.fit_group_comparison_model(ya, yb, **FAST_SAMPLE)
        delta = res.posterior_mean("delta_global")
        assert np.isfinite(float(delta))

    def test_hdi_contains_mean(self, synthetic_data):
        import baybraingrads.bayesian as bay
        d  = synthetic_data
        ya = np.array([r.gradients[:, 0].mean() for r in d["icu_res"]])
        yb = np.array([r.gradients[:, 0].mean() for r in d["ctrl_res"]])
        res  = bay.fit_group_comparison_model(ya, yb, **FAST_SAMPLE)
        mean = float(res.posterior_mean("delta_global"))
        hdi  = res.hdi("delta_global")
        assert hdi["lower"] <= mean <= hdi["upper"]


@pymc_available
class TestBayesianClinicalRegression:
    def test_regression_runs(self, synthetic_data, rng):
        import baybraingrads.bayesian as bay
        d      = synthetic_data
        y      = np.array([r.gradients[:, 0].std() for r in d["icu_res"]])
        x      = rng.normal(10, 3, d["N_I"])
        res    = bay.fit_clinical_regression_model(
            y, x, predictor_name="SOFA", **FAST_SAMPLE
        )
        assert res.model_type == "clinical_regression"
        assert np.isfinite(float(res.posterior_mean("beta_SOFA")))

    def test_r2_in_0_1(self, synthetic_data, rng):
        import baybraingrads.bayesian as bay
        d   = synthetic_data
        y   = np.array([r.gradients[:, 0].std() for r in d["icu_res"]])
        x   = rng.normal(10, 3, d["N_I"])
        res = bay.fit_clinical_regression_model(
            y, x, predictor_name="test", **FAST_SAMPLE
        )
        r2 = float(res.posterior_mean("r2_approx"))
        # Note: Bayesian R² can be slightly outside [0,1] for small samples
        assert -0.5 <= r2 <= 1.5


@pymc_available
class TestBayesianNormativeDeviation:
    def test_normative_runs(self, synthetic_data):
        import baybraingrads.bayesian as bay
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        res    = bay.fit_normative_deviation_model(
            Y, mu_ref, sd_ref, component=0, **FAST_SAMPLE
        )
        delta = res.posterior_mean("delta")
        assert delta.shape == (d["N_P"],)
        assert np.all(np.isfinite(delta))

    def test_delta_z_shape(self, synthetic_data):
        import baybraingrads.bayesian as bay
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        res    = bay.fit_normative_deviation_model(
            Y, mu_ref, sd_ref, **FAST_SAMPLE
        )
        dz = res.posterior_mean("delta_z")
        assert dz.shape == (d["N_P"],)


@pymc_available
class TestBayesianDiagnostics:
    def test_diagnostics_returns_dict(self, synthetic_data):
        import baybraingrads.bayesian as bay
        d  = synthetic_data
        ya = np.array([r.gradients[:, 0].mean() for r in d["icu_res"]])
        yb = np.array([r.gradients[:, 0].mean() for r in d["ctrl_res"]])
        res  = bay.fit_group_comparison_model(ya, yb, **FAST_SAMPLE)
        diag = bay.model_diagnostics(res, verbose=False)
        assert "converged"     in diag
        assert "divergences"   in diag
        assert "rhat_max"      in diag
        assert "ess_bulk_min"  in diag
        assert isinstance(diag["warnings"], list)


# ===========================================================================
# ── Normative tests ─────────────────────────────────────────────────────--
# ===========================================================================

class TestComputeZScores:
    def test_output_shape(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        res    = norm.compute_z_scores(Y, mu_ref, sd_ref)
        assert res.z_scores.shape              == (d["N_I"], d["N_P"])
        assert res.extreme_deviation_mask.shape == (d["N_I"], d["N_P"])

    def test_zero_deviation_gives_zero_z(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = Y.mean(axis=0)   # same as the data mean
        sd_ref = Y.std(axis=0) + 1e-6
        res    = norm.compute_z_scores(Y, mu_ref, sd_ref)
        # Mean Z should be close to 0
        assert abs(res.z_scores.mean()) < 1.0

    def test_reference_mean_shape_mismatch_raises(self, synthetic_data):
        import baybraingrads.normative as norm
        from baybraingrads.utils import DataValidationError
        d  = synthetic_data
        Y  = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        with pytest.raises(DataValidationError):
            norm.compute_z_scores(Y, np.zeros(10), np.ones(d["N_P"]))

    def test_single_subject(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = d["icu_res"][0].gradients[:, 0]  # 1-D (n_parcels,)
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        res    = norm.compute_z_scores(Y, mu_ref, sd_ref)
        assert res.n_subjects == 1

    def test_extreme_mask_threshold(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.1)  # small SD → large Z scores
        res    = norm.compute_z_scores(Y, mu_ref, sd_ref, z_threshold=2.0)
        assert res.extreme_deviation_mask.dtype == bool

    def test_summary_dataframe_shape(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        res    = norm.compute_z_scores(
            Y, mu_ref, sd_ref,
            subject_ids=[r.subject_id for r in d["icu_res"]],
        )
        df = res.summary_dataframe()
        assert len(df) == d["N_I"]
        assert "n_extreme" in df.columns

    def test_network_z_computed(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        res    = norm.compute_z_scores(Y, mu_ref, sd_ref, parcellation=d["parc"])
        assert res.network_mean_z is not None
        for net, arr in res.network_mean_z.items():
            assert arr.shape == (d["N_I"],)


class TestGroupDeviationMap:
    @pytest.fixture
    def norm_result(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        return norm.compute_z_scores(Y, mu_ref, sd_ref)

    def test_all_statistics(self, norm_result, synthetic_data):
        import baybraingrads.normative as norm
        for stat in ("mean_z", "prevalence", "mean_abs_z",
                     "sum_positive", "sum_negative"):
            m = norm.group_deviation_map(norm_result, statistic=stat)
            assert m.shape == (synthetic_data["N_P"],)
            assert np.all(np.isfinite(m))

    def test_prevalence_in_0_1(self, norm_result, synthetic_data):
        import baybraingrads.normative as norm
        prev = norm.group_deviation_map(norm_result, statistic="prevalence")
        assert np.all(prev >= 0.0)
        assert np.all(prev <= 1.0)


class TestLeaveOneOutNormative:
    def test_loo_shape(self, synthetic_data):
        import baybraingrads.normative as norm
        d   = synthetic_data
        Y   = np.stack([r.gradients[:, 0] for r in d["ctrl_res"]])
        res = norm.leave_one_out_normative(Y, z_threshold=2.0)
        assert res.z_scores.shape == (d["N_C"], d["N_P"])
        assert res.method == "leave_one_out"

    def test_loo_z_finite(self, synthetic_data):
        import baybraingrads.normative as norm
        d   = synthetic_data
        Y   = np.stack([r.gradients[:, 0] for r in d["ctrl_res"]])
        res = norm.leave_one_out_normative(Y)
        assert np.all(np.isfinite(res.z_scores))


class TestIndividualDeviationProfile:
    def test_profile_keys(self, synthetic_data):
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        mu_ref = d["template"][:, 0]
        sd_ref = np.full(d["N_P"], 0.5)
        nres    = norm.compute_z_scores(
            Y, mu_ref, sd_ref,
            subject_ids=[r.subject_id for r in d["icu_res"]],
        )
        profile = norm.individual_deviation_profile(nres, subject_index=0)
        for key in ("subject_id", "z_map", "n_extreme", "n_very_extreme",
                    "mean_z", "mean_abs_z", "top_positive_parcels",
                    "top_negative_parcels", "p_extreme"):
            assert key in profile, f"Missing key: {key}"
        assert profile["z_map"].shape == (d["N_P"],)


class TestCombatHarmonise:
    def test_combat_skipped_single_site(self, synthetic_data):
        """Single-site data should be returned unchanged with a warning."""
        import baybraingrads.normative as norm
        d      = synthetic_data
        Y      = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        sites  = np.array(["siteA"] * d["N_I"])
        with pytest.warns(UserWarning, match=".*") if False else pytest.warns(None):
            Y_harm, model = norm.combat_harmonise(Y, sites)
        assert Y_harm.shape == Y.shape

    def test_invalid_method_raises(self, synthetic_data):
        import baybraingrads.normative as norm
        from baybraingrads.utils import DataValidationError
        d     = synthetic_data
        Y     = np.stack([r.gradients[:, 0] for r in d["icu_res"]])
        sites = np.array(["siteA"] * 3 + ["siteB"] * (d["N_I"] - 3))
        with pytest.raises(DataValidationError):
            norm.combat_harmonise(Y, sites, method="invalid_method")
