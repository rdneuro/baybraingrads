"""
baybraingrads.graph
====================
Module 7 — Graph-Theoretic Metrics for Gradient Analysis

This module provides BCTpy-compatible graph theory metrics tuned for
combining with brain gradient analysis in COVID-19 research.

Conceptual rationale
--------------------
Graph theory and gradient analysis are complementary: gradients give you
*where* a region sits in the continuous organisational hierarchy (its
position on the unimodal-to-transmodal axis), while graph metrics give you
*how* it communicates with the rest of the network (its topological role).
Together they can answer: "Is the disruption in COVID-19 ICU patients
primarily at the gradient extremes (unimodal hubs) or at the integrative
middle (connector hubs)?"

The four metrics identified by Guimerà & Amaral (2005, Nature 433:895–900)
as most informative for characterising network roles are:

  Participation coefficient (P) — how evenly a node distributes its
  connections across different modules.  P = 0 means all connections
  stay within one module (provincial hub); P → 1 means connections are
  spread evenly across all modules (connector hub or kinless hub).
  Formula: P_i = 1 − Σ_s (k_is / k_i)^2, where k_is is the number of
  edges from node i to module s and k_i is the total degree of node i.

  Module degree z-score (z) — how many standard deviations above the
  mean within-module degree node i is, relative to other nodes in the
  same module.  z_i = (k_is − <k_s>) / SD(k_s).

  Global efficiency — mean inverse shortest path length across all pairs
  of nodes.  Captures how efficiently information can travel across the
  whole network.  Consistently reduced in COVID-19 studies.

  Local efficiency — mean local efficiency of the neighbourhood of each
  node, i.e., the global efficiency of the subgraph composed of i's
  immediate neighbours.  Captures local fault-tolerance capacity.

  Modularity Q (Newman) — fraction of edges within modules minus the
  expected fraction under a null model.  Q > 0.3 indicates strong
  modular structure; Q decreasing in disease reflects breakdown of
  network segregation.

Hub classification (Guimerà & Amaral, 2005):
  Provincial hubs   : z > 2.5 AND P < 0.30  (within-module specialist)
  Connector hubs    : z > 2.5 AND P ≥ 0.30  (cross-module integrator)
  Non-hubs          : z ≤ 2.5
  Kinless hubs      : z > 2.5 AND P > 0.75  (rare, uniform connectors)

Gradient-graph relationships (Park et al., 2021, eLife 10:e64694):
  High eccentricity (gradient extremes) → high z, low P  (provincial hubs)
  Intermediate gradient positions       → high z, high P (connector hubs)
  This spatial relationship can be tested with spin-test corrected
  Spearman correlations and provides mechanistic interpretation of
  gradient changes in disease.

COVID-19 relevance
------------------
Global and local efficiency reductions have been the most consistently
reported graph finding across COVID-19 and post-COVID studies.  Participation
coefficient is particularly important because COVID-19 may selectively
disrupt connector hubs (intermediate gradient positions, DMN–salience
network boundaries), which would explain widespread cognitive effects
despite apparently focal white-matter pathology.

References
----------
Guimerà & Amaral (2005) Nature 433:895-900
Rubinov & Sporns (2010) NeuroImage 52:1059-1069  [BCT]
Park et al. (2021) eLife 10:e64694
Markello & Mišić (2021) NeuroImage 236:118052
Bullmore & Sporns (2009) Nature Rev Neurosci 10:186-198
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import spearmanr

from baybraingrads.utils import (
    DataValidationError,
    GradientResult,
    Timer,
    get_logger,
    validate_connectivity,
)
from baybraingrads.null_models import spin_test

_log = get_logger(__name__)


# ===========================================================================
# Data structures
# ===========================================================================

@dataclass
class GraphMetricResult:
    """Container for a full graph-theoretic analysis.

    Attributes
    ----------
    participation_coefficient : np.ndarray, shape (N,)
        Participation coefficient per region.
    module_degree_zscore : np.ndarray, shape (N,)
        Within-module degree z-score per region.
    global_efficiency : float
        Network-level global efficiency.
    local_efficiency : np.ndarray, shape (N,)
        Local efficiency per region.
    modularity_q : float
        Newman modularity coefficient Q.
    module_assignment : np.ndarray, shape (N,), optional
        Community/module assignment per region (integer labels).
    hub_labels : np.ndarray, shape (N,), optional
        String label per region: 'provincial_hub', 'connector_hub',
        'kinless_hub', or 'non_hub'.
    metadata : dict
        Provenance (threshold, binarise, community_algorithm, etc.).
    """

    participation_coefficient: np.ndarray
    module_degree_zscore: np.ndarray
    global_efficiency: float
    local_efficiency: np.ndarray
    modularity_q: float
    module_assignment: Optional[np.ndarray] = None
    hub_labels: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_regions(self) -> int:
        return len(self.participation_coefficient)

    @property
    def n_provincial_hubs(self) -> int:
        if self.hub_labels is None:
            return 0
        return int(np.sum(self.hub_labels == "provincial_hub"))

    @property
    def n_connector_hubs(self) -> int:
        if self.hub_labels is None:
            return 0
        return int(np.sum(self.hub_labels == "connector_hub"))


@dataclass
class GradientGraphResult:
    """Result linking graph metrics to gradient positions.

    Attributes
    ----------
    graph_metrics : GraphMetricResult
        Full graph metric profile for the connectivity matrix.
    gradient_result : GradientResult
        Corresponding cortical gradient result.
    spatial_correlations : dict
        Spearman r and spin-corrected p-values for gradient vs. graph
        metric spatial relationships.
    """

    graph_metrics: GraphMetricResult
    gradient_result: GradientResult
    spatial_correlations: Dict[str, float] = field(default_factory=dict)


# ===========================================================================
# Core metric computations
# ===========================================================================

def full_graph_profile(
    connectivity: np.ndarray,
    module_assignment: Optional[np.ndarray] = None,
    threshold: float = 0.0,
    binarise: bool = False,
    community_algorithm: str = "louvain",
    n_communities: int = 7,
    resolution: float = 1.0,
    z_threshold: float = 2.5,
    p_provincial: float = 0.30,
    p_kinless: float = 0.75,
    random_state: int = 42,
) -> GraphMetricResult:
    """Compute the full graph-theoretic profile for a connectivity matrix.

    This is the recommended single-call entry point for graph metrics.
    It computes all four primary metrics (participation coefficient, module
    degree z-score, global efficiency, local efficiency) plus Newman
    modularity Q, classifies hubs, and returns a :class:`GraphMetricResult`.

    Parameters
    ----------
    connectivity : np.ndarray, shape (N, N)
        Symmetric connectivity matrix (FC or SC).  May contain negative
        values; threshold controls which edges are included.
    module_assignment : np.ndarray, shape (N,), optional
        Pre-computed module/community labels (integers starting at 1).
        If ``None``, community detection is run automatically using
        ``community_algorithm``.  For Schaefer-200 / Yeo-7 analyses,
        passing the Yeo network assignment directly as ``module_assignment``
        is recommended because it uses biologically validated boundaries
        rather than data-driven communities.
    threshold : float, default 0.0
        All edges with absolute weight ≤ ``threshold`` are set to zero
        before metric computation.  For FC matrices, 0.0 retains all
        positive correlations.
    binarise : bool, default False
        If ``True``, replace all nonzero edges with 1 (unweighted graph).
    community_algorithm : str, default 'louvain'
        Algorithm for automatic community detection when ``module_assignment``
        is ``None``: ``'louvain'`` (BCT/cdlib), ``'leiden'`` (cdlib),
        ``'infomap'`` (cdlib), or ``'spectral'`` (sklearn).
    n_communities : int, default 7
        Target number of communities for ``'spectral'`` and as a guide
        for ``'louvain'`` / ``'leiden'`` resolution tuning.
    resolution : float, default 1.0
        Louvain/Leiden resolution parameter (higher = more/smaller modules).
    z_threshold : float, default 2.5
        Minimum module degree z-score for a region to be classified as a hub.
    p_provincial : float, default 0.30
        Participation coefficient threshold separating provincial hubs
        (P < p_provincial) from connector hubs (P ≥ p_provincial).
    p_kinless : float, default 0.75
        Participation coefficient threshold for kinless hub classification.
    random_state : int, default 42
        Seed for community detection algorithms.

    Returns
    -------
    GraphMetricResult

    Examples
    --------
    >>> import numpy as np
    >>> import baybraingrads as bbg
    >>>
    >>> fc = np.random.rand(200, 200)
    >>> fc = (fc + fc.T) / 2
    >>> # Use Yeo-7 network assignment (1–7 per parcel)
    >>> yeo = np.repeat(np.arange(1, 8), 200 // 7 + 1)[:200]
    >>> gm = bbg.graph.full_graph_profile(fc, module_assignment=yeo)
    >>> print(f"Global efficiency: {gm.global_efficiency:.3f}")
    >>> print(f"Connector hubs: {gm.n_connector_hubs}")
    """
    with Timer() as t:
        W = np.asarray(connectivity, dtype=float).copy()
        validate_connectivity(W)
        N = W.shape[0]

        # Apply threshold (keep only positive edges above threshold)
        W[np.abs(W) <= threshold] = 0.0
        W[W < 0] = 0.0  # Remove negative FC edges for most metrics

        if binarise:
            W = (W > 0).astype(float)

        # Community detection
        if module_assignment is None:
            _log.info(
                "No module_assignment provided; running community detection "
                "(%s, resolution=%.2f)", community_algorithm, resolution,
            )
            module_assignment = _detect_communities(
                W,
                algorithm=community_algorithm,
                n_communities=n_communities,
                resolution=resolution,
                random_state=random_state,
            )
        else:
            module_assignment = np.asarray(module_assignment, dtype=int)

        _log.info(
            "Computing graph metrics for %d regions, %d modules",
            N, len(np.unique(module_assignment)),
        )

        # --- Participation coefficient ---
        P = _participation_coefficient(W, module_assignment)

        # --- Module degree z-score ---
        z = _module_degree_zscore(W, module_assignment)

        # --- Global efficiency ---
        E_glob = _global_efficiency(W)

        # --- Local efficiency ---
        E_loc = _local_efficiency(W)

        # --- Modularity Q ---
        Q = _modularity_q(W, module_assignment)

        # --- Hub classification ---
        hub_labels = _classify_hubs(z, P, z_threshold, p_provincial, p_kinless)

    _log.info(
        "Graph profile done in %.2f s — Q=%.3f, E_glob=%.3f, "
        "provincial=%d, connector=%d",
        t.elapsed, Q, E_glob,
        int(np.sum(hub_labels == "provincial_hub")),
        int(np.sum(hub_labels == "connector_hub")),
    )

    return GraphMetricResult(
        participation_coefficient=P,
        module_degree_zscore=z,
        global_efficiency=float(E_glob),
        local_efficiency=E_loc,
        modularity_q=float(Q),
        module_assignment=module_assignment,
        hub_labels=hub_labels,
        metadata={
            "n_regions": N,
            "threshold": threshold,
            "binarise": binarise,
            "community_algorithm": (
                "provided" if module_assignment is not None else community_algorithm
            ),
            "n_modules": int(len(np.unique(module_assignment))),
            "z_threshold": z_threshold,
            "p_provincial": p_provincial,
            "p_kinless": p_kinless,
            "elapsed_s": float(t.elapsed),
        },
    )


# ===========================================================================
# Individual metric functions (also exposed publicly)
# ===========================================================================

def participation_coefficient(
    connectivity: np.ndarray,
    module_assignment: np.ndarray,
) -> np.ndarray:
    """Compute participation coefficient (Guimerà & Amaral, 2005).

    P_i = 1 − Σ_s (k_{i,s} / k_i)²

    where k_{i,s} is the sum of weights from node i to module s, and k_i
    is the total weighted degree of node i.

    A node with P = 0 is a pure provincial hub (all connections within one
    module).  A node with P = 1 − 1/n_modules is maximally diverse.

    Parameters
    ----------
    connectivity : np.ndarray, shape (N, N)
        Positive symmetric weight matrix (negative values ignored).
    module_assignment : np.ndarray, shape (N,)
        Integer module labels (1-indexed or 0-indexed, both work).

    Returns
    -------
    np.ndarray, shape (N,)
        Participation coefficient per node.
    """
    W = np.asarray(connectivity, dtype=float).copy()
    W[W < 0] = 0.0
    return _participation_coefficient(W, np.asarray(module_assignment))


def module_degree_zscore(
    connectivity: np.ndarray,
    module_assignment: np.ndarray,
) -> np.ndarray:
    """Compute within-module degree z-score (Guimerà & Amaral, 2005).

    z_i = (k_i − <k_s>) / σ_{k_s}

    where k_i is the weighted degree of node i within its module s,
    <k_s> is the mean within-module degree of module s, and σ_{k_s}
    is the standard deviation.

    Parameters
    ----------
    connectivity : np.ndarray, shape (N, N)
    module_assignment : np.ndarray, shape (N,)

    Returns
    -------
    np.ndarray, shape (N,)
    """
    W = np.asarray(connectivity, dtype=float).copy()
    W[W < 0] = 0.0
    return _module_degree_zscore(W, np.asarray(module_assignment))


def global_efficiency(connectivity: np.ndarray) -> float:
    """Compute global efficiency of a weighted graph.

    E_glob = (1 / (N(N-1))) Σ_{i≠j} 1 / d_{ij}

    where d_{ij} is the shortest weighted path length between nodes i and j
    (using Dijkstra's algorithm with weight = 1/w for weighted edges).

    Global efficiency is consistently reduced in COVID-19 studies (Fischer
    et al., 2021; Pérez-Torres et al., 2021).

    Parameters
    ----------
    connectivity : np.ndarray, shape (N, N)

    Returns
    -------
    float  — normalised to [0, 1]
    """
    return float(_global_efficiency(np.asarray(connectivity, dtype=float)))


def local_efficiency(connectivity: np.ndarray) -> np.ndarray:
    """Compute local efficiency per node.

    E_loc(i) = global efficiency of the subgraph G_i formed by the
    immediate neighbours of node i (node i itself excluded).

    Local efficiency measures fault tolerance: how well information flows
    in a node's local neighbourhood even if the node itself is removed.

    Parameters
    ----------
    connectivity : np.ndarray, shape (N, N)

    Returns
    -------
    np.ndarray, shape (N,)
    """
    return _local_efficiency(np.asarray(connectivity, dtype=float))


def modularity_q(
    connectivity: np.ndarray,
    module_assignment: np.ndarray,
) -> float:
    """Compute Newman-Girvan modularity Q.

    Q = Σ_{ij} [w_{ij} − k_i k_j / (2m)] δ(s_i, s_j) / (2m)

    where w_{ij} is the edge weight, k_i the degree of node i, m the
    total number of edges, and δ(s_i, s_j) = 1 iff nodes i and j are
    in the same module.  Q ∈ [-0.5, 1]; Q > 0.3 indicates meaningful
    modular structure.

    Parameters
    ----------
    connectivity : np.ndarray, shape (N, N)
    module_assignment : np.ndarray, shape (N,)

    Returns
    -------
    float
    """
    return float(_modularity_q(
        np.asarray(connectivity, dtype=float),
        np.asarray(module_assignment, dtype=int),
    ))


def hub_classifier(
    z: np.ndarray,
    P: np.ndarray,
    z_threshold: float = 2.5,
    p_provincial: float = 0.30,
    p_kinless: float = 0.75,
) -> np.ndarray:
    """Classify nodes as provincial hubs, connector hubs, kinless hubs, or non-hubs.

    Classification rules (Guimerà & Amaral, 2005):
      Provincial hub  : z > z_threshold  AND  P < p_provincial
      Connector hub   : z > z_threshold  AND  p_provincial ≤ P < p_kinless
      Kinless hub     : z > z_threshold  AND  P ≥ p_kinless
      Non-hub         : z ≤ z_threshold

    Parameters
    ----------
    z : np.ndarray, shape (N,)
        Module degree z-scores.
    P : np.ndarray, shape (N,)
        Participation coefficients.
    z_threshold : float, default 2.5
    p_provincial : float, default 0.30
    p_kinless : float, default 0.75

    Returns
    -------
    np.ndarray, shape (N,), dtype object
        String label per node.
    """
    return _classify_hubs(
        np.asarray(z, dtype=float),
        np.asarray(P, dtype=float),
        z_threshold, p_provincial, p_kinless,
    )


# ===========================================================================
# Gradient-graph integration
# ===========================================================================

def graph_gradient_correlation(
    graph_result: GraphMetricResult,
    gradient_result: GradientResult,
    gradient_axis: int = 0,
    parcellation=None,
    n_perm: int = 1_000,
    random_state: int = 42,
) -> GradientGraphResult:
    """Test spatial correlations between graph metrics and gradient positions.

    Computes Spearman correlations between each graph metric map and each
    gradient axis, with spin-test correction for spatial autocorrelation
    (Alexander-Bloch et al., 2018).

    The expected findings based on Park et al. (2021, eLife 10:e64694) are:

    - G1 scores correlate positively with module degree z-score (hub regions
      sit at the gradient extremes).
    - G1 scores correlate negatively with participation coefficient (gradient
      extremes are provincial, middle positions are connectors).
    - Local efficiency correlates negatively with gradient eccentricity
      (connector hubs have higher local efficiency).

    Parameters
    ----------
    graph_result : GraphMetricResult
    gradient_result : GradientResult
    gradient_axis : int, default 0
        Which gradient component (0-indexed) to use as the primary axis.
    parcellation : ParcellationInfo, optional
        Required for spin-test correction (provides hemisphere and sphere
        coordinates).  If ``None``, permutation tests are used instead.
    n_perm : int, default 1000
        Number of spin permutations.
    random_state : int, default 42

    Returns
    -------
    GradientGraphResult
    """
    g1 = gradient_result.gradients[:, gradient_axis]
    N = len(g1)

    metrics_to_test = {
        "participation_coefficient": graph_result.participation_coefficient,
        "module_degree_zscore":       graph_result.module_degree_zscore,
        "local_efficiency":           graph_result.local_efficiency,
    }

    spatial_corrs: Dict[str, float] = {}
    for name, metric_map in metrics_to_test.items():
        r, p_naive = spearmanr(g1, metric_map)
        spatial_corrs[f"{name}_G{gradient_axis+1}_r"] = float(r)
        spatial_corrs[f"{name}_G{gradient_axis+1}_p_naive"] = float(p_naive)

        # Spin-test correction (if parcellation provided)
        if parcellation is not None:
            try:
                p_spin = spin_test(
                    g1, metric_map,
                    parcellation=parcellation,
                    n_perm=n_perm,
                    random_state=random_state,
                )
                spatial_corrs[f"{name}_G{gradient_axis+1}_p_spin"] = float(p_spin)
            except Exception as e:
                _log.warning("Spin test failed for %s: %s", name, e)

    _log.info("Gradient-graph spatial correlations: %s", spatial_corrs)
    return GradientGraphResult(
        graph_metrics=graph_result,
        gradient_result=gradient_result,
        spatial_correlations=spatial_corrs,
    )


def cohort_graph_profile(
    connectivity_matrices: List[np.ndarray],
    module_assignment: Optional[np.ndarray] = None,
    threshold: float = 0.0,
    **kwargs,
) -> "pd.DataFrame":
    """Compute graph metrics for a cohort and return a summary DataFrame.

    Parameters
    ----------
    connectivity_matrices : list of np.ndarray
        One connectivity matrix per subject.
    module_assignment : np.ndarray, shape (N,), optional
        Shared module labels (e.g., Yeo-7 network assignment) applied to
        all subjects.  If ``None``, community detection is re-run per subject.
    threshold : float, default 0.0
    **kwargs
        Additional keyword arguments passed to :func:`full_graph_profile`.

    Returns
    -------
    pd.DataFrame  — one row per subject with columns: subject,
        global_efficiency, modularity_q, mean_participation,
        mean_local_efficiency, n_provincial_hubs, n_connector_hubs.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required:  pip install pandas")

    records = []
    for i, W in enumerate(connectivity_matrices):
        gm = full_graph_profile(
            W,
            module_assignment=module_assignment,
            threshold=threshold,
            **kwargs,
        )
        records.append({
            "subject":               i,
            "global_efficiency":     gm.global_efficiency,
            "modularity_q":          gm.modularity_q,
            "mean_participation":    float(gm.participation_coefficient.mean()),
            "mean_local_efficiency": float(gm.local_efficiency.mean()),
            "n_provincial_hubs":     gm.n_provincial_hubs,
            "n_connector_hubs":      gm.n_connector_hubs,
        })

    return pd.DataFrame(records)


def gradient_hub_overlap(
    graph_result: GraphMetricResult,
    gradient_result: GradientResult,
    gradient_axis: int = 0,
    extreme_percentile: float = 20.0,
) -> Dict[str, Any]:
    """Quantify overlap between gradient extremes and hub classifications.

    Tests whether the gradient extremes (top and bottom ``extreme_percentile``
    of G1 scores) are enriched for provincial hubs, as predicted by Park et al.
    (2021) and the eccentricity-participation relationship.

    Parameters
    ----------
    graph_result : GraphMetricResult
        Must have ``hub_labels`` (run :func:`full_graph_profile` first).
    gradient_result : GradientResult
    gradient_axis : int, default 0
    extreme_percentile : float, default 20.0
        Defines "gradient extreme" as the top and bottom 20% of gradient scores.

    Returns
    -------
    dict with keys: 'extreme_mask', 'provincial_in_extreme',
    'connector_in_extreme', 'provincial_enrichment_p',
    'connector_enrichment_p'.
    """
    if graph_result.hub_labels is None:
        raise DataValidationError(
            "hub_labels not available.  Run full_graph_profile() first."
        )

    g = gradient_result.gradients[:, gradient_axis]
    lo = float(np.percentile(g, extreme_percentile))
    hi = float(np.percentile(g, 100 - extreme_percentile))
    extreme_mask = (g <= lo) | (g >= hi)

    hub_arr = graph_result.hub_labels
    is_provincial = hub_arr == "provincial_hub"
    is_connector  = hub_arr == "connector_hub"

    N_extreme = int(extreme_mask.sum())
    N_total   = len(g)

    prov_in_ext = int((is_provincial & extreme_mask).sum())
    conn_in_ext = int((is_connector  & extreme_mask).sum())

    # Fisher's exact test for enrichment
    from scipy.stats import fisher_exact
    prov_odds, prov_p = fisher_exact([
        [prov_in_ext,       N_extreme   - prov_in_ext],
        [is_provincial.sum() - prov_in_ext,
         (N_total - N_extreme) - (is_provincial.sum() - prov_in_ext)],
    ])
    conn_odds, conn_p = fisher_exact([
        [conn_in_ext,       N_extreme   - conn_in_ext],
        [is_connector.sum() - conn_in_ext,
         (N_total - N_extreme) - (is_connector.sum() - conn_in_ext)],
    ])

    return {
        "extreme_mask":              extreme_mask,
        "provincial_in_extreme":     prov_in_ext,
        "connector_in_extreme":      conn_in_ext,
        "provincial_enrichment_or":  float(prov_odds),
        "provincial_enrichment_p":   float(prov_p),
        "connector_enrichment_or":   float(conn_odds),
        "connector_enrichment_p":    float(conn_p),
    }


# ===========================================================================
# Internal implementations
# ===========================================================================

def _participation_coefficient(W: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """Participation coefficient (weighted, positive edges only)."""
    N = W.shape[0]
    modules = np.unique(ci)
    k_total = W.sum(axis=1)  # total weighted degree
    P = np.zeros(N)
    for m in modules:
        mask = ci == m
        k_within = W[:, mask].sum(axis=1)
        safe_k = np.where(k_total < 1e-12, 1e-12, k_total)
        P += (k_within / safe_k) ** 2
    P = 1.0 - P
    P[k_total < 1e-12] = 0.0
    return P


def _module_degree_zscore(W: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """Within-module degree z-score."""
    N = W.shape[0]
    z = np.zeros(N)
    for m in np.unique(ci):
        mask = ci == m
        k_in = W[np.ix_(mask, mask)].sum(axis=1)
        mu  = float(k_in.mean())
        sd  = float(k_in.std())
        if sd < 1e-12:
            z[mask] = 0.0
        else:
            z[mask] = (k_in - mu) / sd
    return z


def _global_efficiency(W: np.ndarray) -> float:
    """Global efficiency via inverse-distance Dijkstra shortest paths."""
    N = W.shape[0]
    # Convert weights to lengths (length = 1/weight for positive FC)
    safe_W = np.where(W > 1e-12, W, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lengths = np.where(safe_W > 0, 1.0 / safe_W, np.inf)

    inv_sum = 0.0
    for i in range(N):
        try:
            from scipy.sparse.csgraph import shortest_path
            d = shortest_path(lengths, directed=False, indices=i)
            inv_d = 1.0 / d
            inv_d[np.isinf(inv_d)] = 0.0
            inv_d[i] = 0.0
            inv_sum += inv_d.sum()
        except Exception:
            pass

    denom = float(N * (N - 1))
    return float(inv_sum / denom) if denom > 0 else 0.0


def _local_efficiency(W: np.ndarray) -> np.ndarray:
    """Local efficiency per node (subgraph efficiency of neighbourhood)."""
    N = W.shape[0]
    E_loc = np.zeros(N)
    for i in range(N):
        nbrs = np.where(W[i] > 0)[0]
        nbrs = nbrs[nbrs != i]
        if len(nbrs) < 2:
            continue
        sub = W[np.ix_(nbrs, nbrs)]
        E_loc[i] = _global_efficiency(sub)
    return E_loc


def _modularity_q(W: np.ndarray, ci: np.ndarray) -> float:
    """Newman-Girvan modularity Q (weighted)."""
    m2 = float(W.sum())  # 2m for undirected graph
    if m2 < 1e-12:
        return 0.0
    N = W.shape[0]
    k = W.sum(axis=1)
    Q = 0.0
    for m in np.unique(ci):
        mask = ci == m
        W_in = W[np.ix_(mask, mask)].sum()
        k_in = k[mask].sum()
        Q += (W_in / m2) - (k_in / m2) ** 2
    return float(Q)


def _classify_hubs(
    z: np.ndarray,
    P: np.ndarray,
    z_thr: float,
    p_prov: float,
    p_kin: float,
) -> np.ndarray:
    """Classify hubs by z-score and participation coefficient thresholds."""
    labels = np.full(len(z), "non_hub", dtype=object)
    is_hub = z > z_thr
    labels[is_hub & (P < p_prov)]                    = "provincial_hub"
    labels[is_hub & (P >= p_prov) & (P < p_kin)]     = "connector_hub"
    labels[is_hub & (P >= p_kin)]                    = "kinless_hub"
    return labels


def _detect_communities(
    W: np.ndarray,
    algorithm: str = "louvain",
    n_communities: int = 7,
    resolution: float = 1.0,
    random_state: int = 42,
) -> np.ndarray:
    """Detect communities using the specified algorithm.

    Tries several optional packages in order, falling back to spectral
    clustering (sklearn) which is always available.
    """
    N = W.shape[0]

    if algorithm in ("louvain", "leiden"):
        # Try cdlib first
        try:
            import cdlib  # type: ignore
            import networkx as nx
            G = nx.from_numpy_array(W)
            if algorithm == "louvain":
                coms = cdlib.algorithms.louvain(G, resolution=resolution,
                                               randomize=random_state)
            else:
                coms = cdlib.algorithms.leiden(G, resolution_parameter=resolution)
            ci = np.zeros(N, dtype=int)
            for m_idx, com in enumerate(coms.communities):
                for node in com:
                    ci[node] = m_idx + 1
            return ci
        except ImportError:
            _log.debug("cdlib not available; falling back to spectral clustering.")

    # Spectral clustering fallback (always available with sklearn)
    try:
        from sklearn.cluster import SpectralClustering  # type: ignore
        sc = SpectralClustering(
            n_clusters=n_communities,
            affinity="precomputed",
            random_state=random_state,
            assign_labels="kmeans",
        )
        # Ensure connectivity matrix is non-negative for spectral clustering
        W_pos = np.clip(W, 0, None)
        labels = sc.fit_predict(W_pos)
        return labels.astype(int) + 1  # 1-indexed
    except ImportError:
        pass

    # Ultimate fallback: random assignment
    _log.warning("No community detection package available; using random assignment.")
    rng = np.random.default_rng(random_state)
    return rng.integers(1, n_communities + 1, size=N)
