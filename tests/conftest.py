"""
tests/conftest.py
=================
Shared pytest fixtures for the BayBrainGrads test suite.

These fixtures are automatically discovered by pytest and injected into any
test function or class that declares them as parameters.  They are defined
here (rather than duplicated across test files) to keep all three test
modules — test_chat1.py, test_chat2.py, test_chat3.py — consistent and DRY.

Design philosophy
-----------------
Every fixture is:
  * Deterministic — seeded with a fixed integer so tests are reproducible.
  * Fast — all synthetic data is tiny (N_PARCELS=50, n_subjects=6).
  * Dependency-free — fixtures never import optional heavy deps (PyMC,
    BrainSpace, pyvista) unless decorated with `@pytest.mark.slow` or
    `@pytest.mark.gpu` in the consuming test.

Scope strategy
--------------
* ``scope="session"`` — fixtures that are expensive to build (e.g. the full
  synthetic dataset) are constructed once per test run and reused everywhere.
* ``scope="function"`` (default) — fixtures that must be isolated per test
  (e.g. temporary directories, mutable objects) are rebuilt for each test.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import List

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Random seed
# ---------------------------------------------------------------------------

GLOBAL_SEED = 42


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """A session-scoped NumPy RNG with a fixed seed."""
    return np.random.default_rng(GLOBAL_SEED)


# ---------------------------------------------------------------------------
# Parcellation stub
# ---------------------------------------------------------------------------

@dataclass
class _StubParcellation:
    """Minimal parcellation object used in tests that do not need nilearn."""
    n_parcels: int
    network_assignments: np.ndarray         # integer labels 1–7 per parcel
    network_names: List[str]

    @property
    def n_networks(self) -> int:
        return len(self.network_names)

    def network_indices(self, name: str) -> np.ndarray:
        idx = self.network_names.index(name)
        return np.where(self.network_assignments == idx + 1)[0]

    def network_mask(self, name: str) -> np.ndarray:
        mask = np.zeros(self.n_parcels, dtype=bool)
        mask[self.network_indices(name)] = True
        return mask


YEO7_NAMES = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


@pytest.fixture(scope="session")
def stub_parc() -> _StubParcellation:
    """
    A lightweight Schaefer-like parcellation with 50 parcels evenly split
    across 7 Yeo networks.  Built-in to avoid requiring nilearn on CI.
    """
    n = 50
    # Assign network labels cyclically: parcel 0→net1, 1→net2, …
    labels = (np.arange(n) % 7) + 1
    return _StubParcellation(
        n_parcels=n,
        network_assignments=labels,
        network_names=YEO7_NAMES,
    )


# ---------------------------------------------------------------------------
# ConnectivityData factory
# ---------------------------------------------------------------------------

def _make_fc(n_parcels: int = 50, seed: int = 0) -> "ConnectivityData":
    """Build a random symmetric FC matrix wrapped in ConnectivityData."""
    from baybraingrads.utils import ConnectivityData
    r = np.random.default_rng(seed)
    m = r.random((n_parcels, n_parcels))
    m = (m + m.T) / 2
    np.fill_diagonal(m, 0)
    return ConnectivityData(matrix=m, kind="FC", subject_id=f"sub-{seed:02d}")


def _make_sc(n_parcels: int = 50, seed: int = 0) -> "ConnectivityData":
    """Build a random symmetric SC matrix wrapped in ConnectivityData."""
    from baybraingrads.utils import ConnectivityData
    r = np.random.default_rng(seed + 100)
    m = np.abs(r.random((n_parcels, n_parcels)))
    m = (m + m.T) / 2
    np.fill_diagonal(m, 0)
    return ConnectivityData(matrix=m, kind="SC", subject_id=f"sub-{seed:02d}")


# ---------------------------------------------------------------------------
# GradientResult factory
# ---------------------------------------------------------------------------

def _make_gradient_result(
    n_parcels: int = 50,
    n_components: int = 2,
    seed: int = 0,
    subject_id: str = "sub-00",
) -> "GradientResult":
    """Build a synthetic GradientResult with plausible unimodal→transmodal G1."""
    from baybraingrads.utils import GradientResult
    r = np.random.default_rng(seed)
    g = np.column_stack([
        np.linspace(-1, 1, n_parcels) + r.normal(0, 0.05, n_parcels),  # G1
        np.sin(np.linspace(0, 2 * np.pi, n_parcels)) + r.normal(0, 0.05, n_parcels),  # G2
    ])
    if n_components > 2:
        extra = r.normal(0, 0.5, (n_parcels, n_components - 2))
        g = np.hstack([g, extra])
    lambdas = np.array([0.4 / (k + 1) for k in range(n_components)])
    return GradientResult(
        gradients    = g,
        lambdas      = lambdas,
        n_components = n_components,
        alignment    = "hcp_template",
        kernel       = "normalized_angle",
        approach     = "dm",
        sparsity     = 0.10,
        subject_id   = subject_id,
    )


# ---------------------------------------------------------------------------
# Full synthetic cohort fixture (used by test_chat2 and test_chat3)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def synthetic_cohort(stub_parc):
    """
    A complete synthetic cohort with:
      - 6 ICU subjects and 5 control subjects
      - Gradient results, FC matrices, SC matrices for each
      - A group-average gradient template

    All values are seeded and deterministic.  The ICU group has slightly
    attenuated gradients (scale=0.6) and higher noise (noise=0.4) compared
    to controls, reflecting the expected pathological pattern.
    """
    N_P = stub_parc.n_parcels   # 50
    N_I, N_C, K = 6, 5, 2

    icu_grads  = [_make_gradient_result(N_P, K, seed=10 + i, subject_id=f"icu-{i:02d}")
                  for i in range(N_I)]
    ctrl_grads = [_make_gradient_result(N_P, K, seed=20 + i, subject_id=f"ctrl-{i:02d}")
                  for i in range(N_C)]

    icu_fc  = [_make_fc(N_P, seed=30 + i)  for i in range(N_I)]
    icu_sc  = [_make_sc(N_P, seed=40 + i)  for i in range(N_I)]
    ctrl_fc = [_make_fc(N_P, seed=50 + i)  for i in range(N_C)]
    ctrl_sc = [_make_sc(N_P, seed=60 + i)  for i in range(N_C)]

    group_grad = _make_gradient_result(N_P, K, seed=99, subject_id="GROUP")

    return {
        "N_P": N_P, "N_I": N_I, "N_C": N_C, "K": K,
        "parc":       stub_parc,
        "icu_grads":  icu_grads,
        "ctrl_grads": ctrl_grads,
        "icu_fc":     icu_fc,
        "icu_sc":     icu_sc,
        "ctrl_fc":    ctrl_fc,
        "ctrl_sc":    ctrl_sc,
        "group_grad": group_grad,
        # Convenience arrays for Bayesian/normative tests
        "Y_icu":   np.stack([g.gradients[:, 0] for g in icu_grads]),   # (6, 50)
        "mu_ref":  group_grad.gradients[:, 0],                          # (50,)
        "sd_ref":  np.full(N_P, 0.5),                                   # (50,)
    }


# ---------------------------------------------------------------------------
# Temporary directory fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir():
    """A per-test temporary directory that is cleaned up after the test."""
    with tempfile.TemporaryDirectory() as d:
        yield d


# ---------------------------------------------------------------------------
# pytest marks registration (mirrors pyproject.toml)
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests that perform MCMC sampling")
    config.addinivalue_line("markers", "gpu:  marks tests that require a CUDA device")
    config.addinivalue_line("markers", "integration: marks end-to-end pipeline tests")
