"""
BayBrainGrads
=============
A Python library for **Bayesian Multimodal Brain Gradient Analysis** in clinical
neuroimaging, purpose-built for the COVID-19 ICU cohort study but designed to be
fully general for any small-sample clinical gradient study.

The library orchestrates a complete pipeline spanning five methodological pillars:

    1. **Gradient computation**  — BrainSpace diffusion-map embedding with
       Procrustes alignment to the HCP S1200 reference space.
    2. **Null models**           — Spin permutations, Moran spectral randomisation
       (MSR), BrainSMASH variogram surrogates, and eigenstrapping.
    3. **SC-FC coupling**        — Per-region Spearman coupling profiles and the
       multilinear-regression approach of Vázquez-Rodríguez et al. (2019).
    4. **Bayesian inference**    — PyMC v5+ hierarchical models with Yeo-network
       hyperpriors, partial pooling, empirical-Bayes informative priors from HCP,
       and full ArviZ diagnostics.
    5. **Normative modelling**   — Z-score deviation maps against the HCP S1200
       reference distribution; PCNtoolkit interface; ComBat harmonisation.

Secondary pillars (Chat 3 of 3):
    6. **Hippocampal gradients** — HippUnfold surface loading, HippoMaps
       alignment, and cortical–hippocampal joint embedding.
    7. **Graph theory**          — BCTpy wrappers for participation coefficient,
       module degree z-score, global/local efficiency, and modularity Q.
    8. **Machine learning**      — Nested stratified CV, elastic-net / linear-SVM,
       SHAP, UMAP; n=23-validated methodology.
    9. **Visualisation**         — A unified supermodule built on surfplot, nilearn,
       matplotlib, and seaborn with publication-quality defaults.

Conceptual design principles
-----------------------------
* Every public function has explicit, validated defaults that implement the
  methodologically recommended settings (e.g., α=0.5, 10 % sparsity, 2 000 NUTS
  draws × 4 chains, 89 % HDI) — you can always override them.
* All computationally expensive operations accept a ``n_jobs`` or ``n_cores``
  parameter and return structured objects (dataclasses or xarray Datasets) that
  carry their provenance metadata.
* Functions are "pipeline-composable": outputs of one module are the inputs of
  the next without format conversions.
* Spatial autocorrelation is always respected — every statistical test that
  involves a brain map uses one of the four validated null-model families by
  default.

Quick start
-----------
>>> import baybraingrads as bbg
>>>
>>> # 1. Load connectivity matrices (FC + SC) already computed from rs-fMRI / dMRI
>>> fc = bbg.io.load_connectivity("fc_matrix.npz", kind="FC")
>>> sc = bbg.io.load_connectivity("sc_matrix.npz", kind="SC")
>>>
>>> # 2. Load Schaefer-200/Yeo-7 parcellation metadata
>>> parc = bbg.parcellation.load_schaefer(n_parcels=200, yeo_networks=7)
>>>
>>> # 3. Compute gradients aligned to the HCP template
>>> result = bbg.gradients.compute_gradients(fc, parcellation=parc,
...                                           n_components=3,
...                                           align_to_hcp=True)
>>>
>>> # 4. Compute summary metrics per Yeo network
>>> metrics = bbg.metrics.network_metrics(result, parcellation=parc)
>>>
>>> # 5. Spin-test: is G1 correlated with T1w/T2w myelination?
>>> p_spin = bbg.null_models.spin_test(result.gradients[:, 0], myelin_map,
...                                    parcellation=parc, n_perm=10_000)

References
----------
Margulies et al. (2016) PNAS 113:12574-12579
Vos de Wael et al. (2020) Commun Biol 3:103
Vázquez-Rodríguez et al. (2019) PNAS 116:21219-21227
Alexander-Bloch et al. (2018) NeuroImage 178:540-551
Markello & Mišić (2021) NeuroImage 236:118052
Schaefer et al. (2018) Cereb Cortex 28:3095-3114
DeKraker et al. (2022) eLife 11:e77945
Chen et al. (2019) Hum Brain Mapp 40:4072-4090
"""

__version__ = "0.1.0"
__author__  = "BayBrainGrads Contributors"
__license__ = "MIT"

# ---------------------------------------------------------------------------
# Lazy sub-module imports — keeps startup time low when only part of the
# pipeline is needed.
# ---------------------------------------------------------------------------
from importlib import import_module as _imp
import sys as _sys

def __getattr__(name: str):
    _submodules = {
        "io",
        "parcellation",
        "gradients",
        "metrics",
        "null_models",
        "scfc",
        "bayesian",
        "normative",
        "hippocampal",
        "graph",
        "ml",
        "viz",
        "utils",
    }
    if name in _submodules:
        module = _imp(f"baybraingrads.{name}")
        _sys.modules[f"baybraingrads.{name}"] = module
        return module
    raise AttributeError(f"module 'baybraingrads' has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Convenience re-exports of the most-used entry points
# ---------------------------------------------------------------------------
from baybraingrads.utils import (           # noqa: E402
    set_random_seed,
    get_logger,
    BayBrainGradsError,
    DataValidationError,
)

__all__ = [
    # Sub-modules (lazily imported)
    "io",
    "parcellation",
    "gradients",
    "metrics",
    "null_models",
    "scfc",
    "bayesian",
    "normative",
    "hippocampal",
    "graph",
    "ml",
    "viz",
    "utils",
    # Convenience re-exports
    "set_random_seed",
    "get_logger",
    "BayBrainGradsError",
    "DataValidationError",
    # Version info
    "__version__",
]
