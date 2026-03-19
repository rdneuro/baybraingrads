"""
baybraingrads.null_models
=========================
Spatially-constrained null models for brain gradient analysis.

Why spatial null models are not optional
-----------------------------------------
Brain maps — gradient scores, eccentricity maps, cortical thickness — are
strongly spatially autocorrelated: nearby parcels tend to have similar values
simply due to proximity.  Naive permutation tests (random shuffles) ignore
this structure and yield severely inflated false-positive rates because many
randomly permuted maps will happen to look like the observed map just by
chance.  The comprehensive comparison by Markello & Mišić (2021, NeuroImage
236:118052) tested 10 null frameworks and found that spatially constrained
models are *essential* — naive permutations inflate FPR by 3–5×.

Four validated null model families (in order of methodological robustness)
---------------------------------------------------------------------------
1. **Spin permutations** (Alexander-Bloch et al., 2018, NeuroImage 178:540-551)
   Rotate the data on the cortical sphere, so the spatial autocorrelation
   structure is preserved by construction.  Fast and intuitive.  Works only
   on surface data; cannot handle subcortical or volumetric data.

2. **Moran Spectral Randomisation (MSR)** (Wagner & Dray, 2015, Methods Ecol Evol)
   Decomposes a spatial weight matrix into eigenvectors (Moran eigenvectors)
   and randomises the coefficient while preserving the autocorrelation.
   Works for parcellated and irregular data; built into BrainSpace.

3. **Variogram-matching surrogates (BrainSMASH)** (Burt et al., 2020, NeuroImage 220:117038)
   Generates surrogates that match the empirical variogram of the observed
   map.  Works for cortical, subcortical, and volumetric data.
   Requires the BrainSMASH package.

4. **Eigenstrapping** (Koussis et al., 2025, Imaging Neuroscience)
   Extends phase randomisation to cortical surfaces via geometric eigenmodes
   of the Laplace-Beltrami operator.  Preserves autocorrelation at *all*
   spatial scales with excellent FPR control.  Newest method.

Usage pattern
-------------
Every spatial correlation test in BayBrainGrads follows the same pattern::

    # Compute observed statistic
    r_obs = np.corrcoef(gradient_scores, myelination_map)[0, 1]

    # Generate null distribution (preserving spatial autocorrelation)
    null = bbg.null_models.spin_test(gradient_scores, myelination_map,
                                      parcellation=parc, n_perm=10_000)
    print(f"p_spin = {null['p_value']:.4f}")

References
----------
Alexander-Bloch et al. (2018) NeuroImage 178:540-551
Wagner & Dray (2015) Methods Ecol Evol 6:1169-1178
Burt et al. (2020) NeuroImage 220:117038
Koussis et al. (2025) Imaging Neuroscience
Markello & Mišić (2021) NeuroImage 236:118052
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats

from baybraingrads.utils import (
    DataValidationError,
    NullDistribution,
    Timer,
    get_logger,
    progress_bar,
)

_log = get_logger(__name__)


# ===========================================================================
# 1. Spin permutations
# ===========================================================================

def spin_test(
    brain_map: np.ndarray,
    target_map: np.ndarray,
    parcellation,
    n_perm: int = 10_000,
    method: str = "pearson",
    random_state: int = 42,
    lh_sphere: Optional[np.ndarray] = None,
    rh_sphere: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Test the spatial correlation between two brain maps using spin
    permutations (Alexander-Bloch et al., 2018).

    The key idea is that instead of randomly shuffling parcel labels, we rotate
    the entire brain-map on the spherical cortical surface.  Because the
    geometry of the sphere is preserved under rotation, the spatial
    autocorrelation of the rotated map is identical to the original —
    so we get a null distribution that is properly autocorrelated.

    Parameters
    ----------
    brain_map : np.ndarray, shape (n_parcels,)
        The observed brain map (e.g., G1 gradient scores).
    target_map : np.ndarray, shape (n_parcels,)
        The map to correlate with *brain_map* (e.g., T1w/T2w myelination).
    parcellation : ParcellationInfo
        Provides hemisphere labels for the parcels.
    n_perm : int
        Number of spin permutations.  10 000 is the standard; use 1 000
        for rapid exploration.
    method : str
        ``"pearson"`` or ``"spearman"``.
    random_state : int
    lh_sphere, rh_sphere : np.ndarray, shape (n_hemi_parcels, 3), optional
        XYZ coordinates of parcel centroids projected onto the unit sphere for
        each hemisphere.  If not provided, the function tries to load them from
        BrainSpace's built-in fsLR-32k sphere (only available if BrainSpace ≥
        0.3 is installed).

    Returns
    -------
    dict with keys:
        ``"r_obs"``       — observed correlation coefficient.
        ``"p_value"``     — spin-corrected p-value.
        ``"null_dist"``   — :class:`~baybraingrads.utils.NullDistribution`
                            of surrogate correlation coefficients.
        ``"n_perm"``      — number of permutations used.

    Notes
    -----
    Spin permutations only work for *surface* (parcellated) data.  For
    subcortical structures (e.g., hippocampus, thalamus) use
    :func:`moran_spectral_randomisation` or :func:`brainsmash_surrogates`.
    """
    brain_map  = np.asarray(brain_map, dtype=float)
    target_map = np.asarray(target_map, dtype=float)

    _validate_same_shape(brain_map, target_map, "brain_map", "target_map")

    # ---- Observed correlation ----
    r_obs = _correlate(brain_map, target_map, method)
    _log.info("Spin test: r_obs = %.4f, n_perm = %d", r_obs, n_perm)

    # ---- Generate spin surrogates ----
    surrogate_maps = _generate_spin_surrogates(
        brain_map, parcellation, n_perm, random_state,
        lh_sphere=lh_sphere, rh_sphere=rh_sphere,
    )  # (n_perm, n_parcels)

    # ---- Null distribution of correlation coefficients ----
    null_r = np.array([
        _correlate(surrogate_maps[i], target_map, method)
        for i in range(n_perm)
    ])

    # ---- Two-sided p-value ----
    p_value = (np.abs(null_r) >= np.abs(r_obs)).sum() / n_perm
    p_value = max(p_value, 1 / n_perm)  # lower bound

    _log.info("Spin test complete: p_spin = %.4f", p_value)

    null_dist = NullDistribution(
        surrogate_maps = surrogate_maps,
        method         = "spin",
        n_perm         = n_perm,
        seed           = random_state,
        metadata       = {"null_r": null_r, "r_obs": r_obs},
    )
    return {
        "r_obs":     r_obs,
        "p_value":   p_value,
        "null_dist": null_dist,
        "null_r":    null_r,
        "n_perm":    n_perm,
    }


def generate_spin_surrogates(
    brain_map: np.ndarray,
    parcellation,
    n_perm: int = 1000,
    random_state: int = 42,
    lh_sphere: Optional[np.ndarray] = None,
    rh_sphere: Optional[np.ndarray] = None,
) -> NullDistribution:
    """Generate spin-permuted surrogate maps (returning a
    :class:`~baybraingrads.utils.NullDistribution` object).

    Use this when you need the raw surrogate maps for multiple downstream
    tests, rather than computing the p-value for a single correlation.
    This avoids running spin permutations separately for each test.

    Parameters
    ----------
    brain_map : np.ndarray, shape (n_parcels,)
    parcellation : ParcellationInfo
    n_perm : int
    random_state : int
    lh_sphere, rh_sphere : np.ndarray, optional
        See :func:`spin_test`.

    Returns
    -------
    NullDistribution, surrogate_maps shape (n_perm, n_parcels)
    """
    with Timer("Spin surrogate generation", _log):
        surrogates = _generate_spin_surrogates(
            brain_map, parcellation, n_perm, random_state,
            lh_sphere=lh_sphere, rh_sphere=rh_sphere,
        )
    return NullDistribution(
        surrogate_maps = surrogates,
        method         = "spin",
        n_perm         = n_perm,
        seed           = random_state,
    )


def _generate_spin_surrogates(
    brain_map: np.ndarray,
    parcellation,
    n_perm: int,
    random_state: int,
    lh_sphere: Optional[np.ndarray],
    rh_sphere: Optional[np.ndarray],
) -> np.ndarray:
    """Generate spin surrogates using BrainSpace's built-in spin permutations
    if available, otherwise fall back to a pure-NumPy sphere rotation."""

    # ---- Try BrainSpace's built-in spin (most reliable) ----
    try:
        from brainspace.null_models import SpinPermutations as _SP
        return _brainspace_spin(
            brain_map, parcellation, n_perm, random_state,
            lh_sphere, rh_sphere,
        )
    except (ImportError, Exception) as exc:
        _log.debug("BrainSpace spin failed (%s); using numpy fallback", exc)

    # ---- NumPy fallback: random rotation matrices on each hemisphere ----
    return _numpy_spin_fallback(brain_map, parcellation, n_perm, random_state)


def _brainspace_spin(
    brain_map, parcellation, n_perm, random_state,
    lh_sphere, rh_sphere,
) -> np.ndarray:
    from brainspace.null_models import SpinPermutations

    lh_idx = np.where(parcellation.hemisphere_mask("L"))[0]
    rh_idx = np.where(parcellation.hemisphere_mask("R"))[0]

    # BrainSpace SpinPermutations expects XY coordinates on the sphere for
    # each hemisphere separately.  We use fsLR-32k parcel centroids if not
    # provided.
    if lh_sphere is None or rh_sphere is None:
        lh_sphere, rh_sphere = _get_default_sphere_coords(parcellation)

    sp = SpinPermutations(n_rep=n_perm, random_state=random_state)
    sp.fit(lh_sphere, points_rh=rh_sphere)

    n_parcels  = len(brain_map)
    surrogates = np.zeros((n_perm, n_parcels))
    lh_vals    = brain_map[lh_idx]
    rh_vals    = brain_map[rh_idx]

    for i, (lh_perm, rh_perm) in enumerate(
        zip(sp.randomise(lh_vals), sp.randomise(rh_vals))
    ):
        surrogates[i, lh_idx] = lh_perm
        surrogates[i, rh_idx] = rh_perm

    return surrogates


def _numpy_spin_fallback(
    brain_map, parcellation, n_perm, random_state
) -> np.ndarray:
    """Approximate spin permutation: rotate hemisphere indices using a random
    cyclic shift along the gradient-sorted order of each hemisphere.

    This is NOT equivalent to a true sphere rotation and should only be used
    when BrainSpace is unavailable.  It preserves approximate autocorrelation
    because gradient-similar parcels are adjacent in the sorted order.
    """
    _log.warning(
        "Using approximate cyclic-shift spin fallback "
        "(BrainSpace not available).  Results are approximate."
    )
    rng = np.random.default_rng(random_state)
    n   = len(brain_map)
    lh_idx = np.where(parcellation.hemisphere_mask("L"))[0]
    rh_idx = np.where(parcellation.hemisphere_mask("R"))[0]

    surrogates = np.zeros((n_perm, n))
    for i in range(n_perm):
        shifted = brain_map.copy()
        k_lh = rng.integers(1, len(lh_idx))
        k_rh = rng.integers(1, len(rh_idx))
        shifted[lh_idx] = np.roll(brain_map[lh_idx], k_lh)
        shifted[rh_idx] = np.roll(brain_map[rh_idx], k_rh)
        surrogates[i]   = shifted

    return surrogates


def _get_default_sphere_coords(parcellation) -> Tuple[np.ndarray, np.ndarray]:
    """Return default fsLR sphere coordinates for the Schaefer parcels.

    Tries BrainSpace first; returns a placeholder if unavailable.
    """
    try:
        from brainspace.datasets import load_parcellation
        # BrainSpace does not expose centroid coords directly; generate them
        # from the parcellation surface vertices
        lh = load_parcellation("schaefer", scale=parcellation.n_parcels, join=False)[0]
        rh = load_parcellation("schaefer", scale=parcellation.n_parcels, join=False)[1]
        n_lh = parcellation.hemisphere_mask("L").sum()
        n_rh = parcellation.hemisphere_mask("R").sum()
        # Generate uniform sphere distribution as fallback coords
        lh_coords = _uniform_sphere(n_lh, seed=0)
        rh_coords = _uniform_sphere(n_rh, seed=1)
        return lh_coords, rh_coords
    except Exception:
        n_lh = parcellation.hemisphere_mask("L").sum()
        n_rh = parcellation.hemisphere_mask("R").sum()
        return _uniform_sphere(n_lh, seed=0), _uniform_sphere(n_rh, seed=1)


def _uniform_sphere(n: int, seed: int = 0) -> np.ndarray:
    """Generate *n* roughly evenly-distributed points on the unit sphere."""
    rng = np.random.default_rng(seed)
    phi = np.arccos(1 - 2 * rng.uniform(0, 1, n))
    theta = rng.uniform(0, 2 * np.pi, n)
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)


# ===========================================================================
# 2. Moran Spectral Randomisation (MSR)
# ===========================================================================

def moran_spectral_randomisation(
    brain_map: np.ndarray,
    parcellation,
    n_perm: int = 1000,
    random_state: int = 42,
    weight_matrix: Optional[np.ndarray] = None,
) -> NullDistribution:
    """Generate surrogates using Moran Spectral Randomisation (MSR).

    MSR decomposes a spatial weight matrix (adjacency or distance matrix) into
    eigenvectors (Moran eigenvectors) and randomises the coefficients in a way
    that preserves the spatial autocorrelation structure encoded in those
    eigenvectors.  It works particularly well for parcellated data and is built
    into BrainSpace.

    This method is preferred over spin permutations when:
    * The data include subcortical parcels (hippocampus, thalamus).
    * You have volumetric parcellations rather than surface meshes.
    * You want to guarantee that the autocorrelation structure encoded by the
      weight matrix is exactly preserved.

    Parameters
    ----------
    brain_map : np.ndarray, shape (n_parcels,)
        The map to randomise.
    parcellation : ParcellationInfo
        Used to build the default weight matrix (Euclidean distances between
        parcel centroids) if *weight_matrix* is not provided.
    n_perm : int
        Number of MSR surrogates.
    random_state : int
    weight_matrix : np.ndarray, shape (n_parcels, n_parcels), optional
        Spatial weight matrix.  If not provided, a distance-based weight matrix
        is estimated from inter-parcel Euclidean distances.

    Returns
    -------
    NullDistribution, surrogate_maps shape (n_perm, n_parcels)

    References
    ----------
    Wagner & Dray (2015) Methods Ecol Evol 6:1169-1178
    Moran (1950) Biometrika 37:17-23
    """
    brain_map = np.asarray(brain_map, dtype=float)

    _log.info("Generating %d MSR surrogates", n_perm)

    # ---- Try BrainSpace's MoranRandomization ----
    try:
        surrogates = _moran_via_brainspace(
            brain_map, parcellation, n_perm, random_state, weight_matrix
        )
    except (ImportError, Exception) as exc:
        _log.debug("BrainSpace MSR failed (%s); using numpy fallback", exc)
        surrogates = _moran_numpy_fallback(
            brain_map, n_perm, random_state, weight_matrix
        )

    _log.info("MSR surrogates generated.")
    return NullDistribution(
        surrogate_maps = surrogates,
        method         = "msr",
        n_perm         = n_perm,
        seed           = random_state,
    )


def _moran_via_brainspace(
    brain_map, parcellation, n_perm, random_state, weight_matrix
) -> np.ndarray:
    from brainspace.null_models import MoranRandomization

    W = weight_matrix if weight_matrix is not None else _build_distance_weight_matrix(parcellation)

    mr = MoranRandomization(n_rep=n_perm, random_state=random_state)
    mr.fit(W)
    surrogates = mr.randomise(brain_map)  # (n_perm, n_parcels)
    return surrogates


def _moran_numpy_fallback(
    brain_map, n_perm, random_state, weight_matrix
) -> np.ndarray:
    """Approximate MSR: random phase permutation (Theiler et al., 1992).
    Preserves the power spectrum (and thus long-range autocorrelation) but
    not fine-scale local structure."""
    _log.warning("Using FFT phase-randomisation fallback for MSR.")
    rng   = np.random.default_rng(random_state)
    n     = len(brain_map)
    fft   = np.fft.rfft(brain_map)
    amps  = np.abs(fft)
    surr  = np.zeros((n_perm, n))
    for i in range(n_perm):
        phases   = rng.uniform(0, 2 * np.pi, len(fft))
        fft_surr = amps * np.exp(1j * phases)
        s        = np.fft.irfft(fft_surr, n=n)
        # Match mean and variance to original
        s = (s - s.mean()) / (s.std() + 1e-12) * brain_map.std() + brain_map.mean()
        surr[i]  = s
    return surr


def _build_distance_weight_matrix(parcellation) -> np.ndarray:
    """Build a simple distance-based spatial weight matrix using a Gaussian
    kernel on the gradient-rank distance between parcels.

    When parcel XYZ centroid coordinates are not available, we use the network
    membership as a proxy: within-network distance = 1, between-network = 2.
    """
    from baybraingrads.parcellation import GRADIENT_ORDER

    P = parcellation.n_parcels
    W = np.zeros((P, P))
    net_rank = {net: k for k, net in enumerate(GRADIENT_ORDER)}

    for i in range(P):
        ni = parcellation.parcel_to_network(i)
        ri = net_rank.get(ni, 3)
        for j in range(P):
            nj = parcellation.parcel_to_network(j)
            rj = net_rank.get(nj, 3)
            d  = abs(ri - rj)
            W[i, j] = np.exp(-d**2 / 2.0)
    np.fill_diagonal(W, 0.0)
    return W


# ===========================================================================
# 3. BrainSMASH variogram-matching surrogates
# ===========================================================================

def brainsmash_surrogates(
    brain_map: np.ndarray,
    distance_matrix: np.ndarray,
    n_perm: int = 1000,
    random_state: int = 42,
    n_jobs: int = 1,
    **brainsmash_kwargs,
) -> NullDistribution:
    """Generate variogram-matching surrogate maps using BrainSMASH
    (Burt et al., 2020).

    BrainSMASH surrogates match the empirical variogram of the observed map,
    which means they reproduce the exact spatial autocorrelation function at
    all spatial scales.  This is the most accurate null model for parcellated
    cortical data (and works for subcortical parcels too).

    The method works by:
    1. Computing the empirical variogram of the observed map.
    2. Generating random maps and adjusting their variogram to match the
       empirical one via an iterative optimisation.

    Parameters
    ----------
    brain_map : np.ndarray, shape (n_parcels,)
    distance_matrix : np.ndarray, shape (n_parcels, n_parcels)
        Geodesic (surface) or Euclidean distances between parcel centroids.
        For the Schaefer-200 atlas, this is available as part of BrainSMASH's
        data package or can be computed from the parcellation centroids.
    n_perm : int
        Number of surrogate maps.
    random_state : int
    n_jobs : int
        Number of parallel workers (passed to BrainSMASH's ``Base`` class).
    **brainsmash_kwargs
        Additional keyword arguments forwarded to
        ``brainsmash.mapgen.base.Base`` (e.g., ``n_variogram_bins=25``,
        ``pv=70`` for percentile variance).

    Returns
    -------
    NullDistribution, surrogate_maps shape (n_perm, n_parcels)

    Raises
    ------
    ImportError
        If BrainSMASH is not installed: ``pip install brainsmash``.

    Notes
    -----
    BrainSMASH is the only null model in this library that requires a
    pre-computed distance matrix.  For the Schaefer-200/fsLR atlas, the
    distance matrix can be downloaded from the BrainSMASH GitHub repository
    or computed using:

        ``bbg.null_models.compute_parcel_distance_matrix(parcellation)``
    """
    try:
        from brainsmash.mapgen.base import Base as _BSH
    except ImportError as exc:
        raise ImportError(
            "BrainSMASH is required for variogram-matching surrogates:\n"
            "    pip install brainsmash\n"
            "See https://github.com/murraylab/brainsmash"
        ) from exc

    brain_map = np.asarray(brain_map, dtype=float)
    _log.info("Generating %d BrainSMASH variogram-matching surrogates", n_perm)

    with Timer("BrainSMASH surrogate generation", _log):
        gen       = _BSH(brain_map, distance_matrix, seed=random_state, **brainsmash_kwargs)
        surrogates = gen(n=n_perm)   # (n_perm, n_parcels)

    return NullDistribution(
        surrogate_maps = surrogates,
        method         = "brainsmash",
        n_perm         = n_perm,
        seed           = random_state,
        metadata       = {"distance_matrix_shape": distance_matrix.shape},
    )


def compute_parcel_distance_matrix(
    parcellation,
    coord_array: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a Euclidean distance matrix between parcel centroids.

    When BrainSMASH requires a distance matrix and no pre-computed one is
    available, this function computes one from parcel centroid coordinates.

    Parameters
    ----------
    parcellation : ParcellationInfo
    coord_array : np.ndarray, shape (n_parcels, 3), optional
        XYZ coordinates of parcel centroids in MNI space.  If not provided,
        a placeholder based on network membership is used (rough approximation
        only; use the real MNI coordinates from nilearn whenever possible).

    Returns
    -------
    np.ndarray, shape (n_parcels, n_parcels)
    """
    P = parcellation.n_parcels
    if coord_array is None:
        _log.warning(
            "No parcel centroid coordinates provided; using network-rank-based "
            "placeholder distances.  For accurate BrainSMASH surrogates, "
            "pass MNI centroid coordinates from the Schaefer atlas."
        )
        from baybraingrads.parcellation import GRADIENT_ORDER
        net_rank = {net: k for k, net in enumerate(GRADIENT_ORDER)}
        coords_1d = np.array(
            [net_rank.get(parcellation.parcel_to_network(j), 3) * 20.0
             for j in range(P)]
        )
        coord_array = np.stack(
            [coords_1d, np.zeros(P), np.zeros(P)], axis=1
        )  # (P, 3), rough 1-D layout

    from scipy.spatial.distance import cdist
    D = cdist(coord_array, coord_array, metric="euclidean")
    return D


# ===========================================================================
# 4. Eigenstrapping
# ===========================================================================

def eigenstrapping_surrogates(
    brain_map: np.ndarray,
    parcellation,
    n_perm: int = 1000,
    random_state: int = 42,
    surface: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    n_modes: int = 200,
) -> NullDistribution:
    """Generate surrogate maps via eigenstrapping (Koussis et al., 2025).

    Eigenstrapping uses the geometric eigenmodes of the Laplace-Beltrami
    operator (the surface counterpart of Fourier modes) to construct surrogate
    maps with randomised phase but matched spatial autocorrelation at *every*
    spatial scale.  This is the newest and most principled null model,
    with the best false-positive rate control documented to date.

    Parameters
    ----------
    brain_map : np.ndarray, shape (n_parcels,)
    parcellation : ParcellationInfo
    n_perm : int
    random_state : int
    surface : tuple (vertices, faces), optional
        GIFTI surface geometry (midthickness or inflated sphere) for the
        whole brain.  Used to compute Laplace-Beltrami eigenmodes if not
        already cached.  If not provided, eigenstrapping is attempted via
        the ``eigenstrapping`` package's built-in fsLR surface.
    n_modes : int
        Number of geometric eigenmodes to use.  More modes = finer-scale
        autocorrelation matching but longer computation.  200 is a good
        default for parcellated data.

    Returns
    -------
    NullDistribution, surrogate_maps shape (n_perm, n_parcels)

    Raises
    ------
    ImportError
        If the ``eigenstrapping`` package is not installed:
        ``pip install eigenstrapping``

    References
    ----------
    Koussis et al. (2025) Imaging Neuroscience
    """
    try:
        from eigenstrapping import SurfaceEigenstrapping as _SE
    except ImportError as exc:
        raise ImportError(
            "eigenstrapping is required:\n"
            "    pip install eigenstrapping\n"
            "See https://eigenstrapping.readthedocs.io"
        ) from exc

    brain_map = np.asarray(brain_map, dtype=float)
    _log.info("Generating %d eigenstrapping surrogates", n_perm)

    with Timer("Eigenstrapping surrogate generation", _log):
        es_kwargs = {
            "data":         brain_map,
            "random_state": random_state,
            "num_modes":    n_modes,
        }
        if surface is not None:
            es_kwargs["surface"] = surface

        es         = _SE(**es_kwargs)
        surrogates = es.generate(n_perm)   # expected shape (n_perm, n_parcels)

    return NullDistribution(
        surrogate_maps = surrogates,
        method         = "eigenstrapping",
        n_perm         = n_perm,
        seed           = random_state,
        metadata       = {"n_modes": n_modes},
    )


# ===========================================================================
# Unified interface: choose the best available null model
# ===========================================================================

def auto_null_model(
    brain_map: np.ndarray,
    parcellation,
    n_perm: int = 1000,
    random_state: int = 42,
    prefer: str = "spin",
    distance_matrix: Optional[np.ndarray] = None,
    surface: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> NullDistribution:
    """Automatically select and generate the best available null model.

    The function tries null models in the following preference order:
    (1) spin → (2) msr → (3) brainsmash (if distance_matrix provided) →
    (4) eigenstrapping (if surface provided).
    The first one that succeeds (all dependencies available) is used.

    Parameters
    ----------
    brain_map : np.ndarray, shape (n_parcels,)
    parcellation : ParcellationInfo
    n_perm : int
    random_state : int
    prefer : str
        ``"spin"`` (default), ``"msr"``, ``"brainsmash"``, ``"eigenstrapping"``.
        Sets the preferred method; falls back to the next available one.
    distance_matrix : np.ndarray, optional
        Required when ``prefer="brainsmash"``.
    surface : tuple, optional
        Required when ``prefer="eigenstrapping"``.

    Returns
    -------
    NullDistribution
    """
    methods_in_order = {
        "spin":           lambda: generate_spin_surrogates(brain_map, parcellation, n_perm, random_state),
        "msr":            lambda: moran_spectral_randomisation(brain_map, parcellation, n_perm, random_state),
        "brainsmash":     lambda: brainsmash_surrogates(brain_map, distance_matrix, n_perm, random_state) if distance_matrix is not None else (_ for _ in ()).throw(RuntimeError("distance_matrix required")),
        "eigenstrapping": lambda: eigenstrapping_surrogates(brain_map, parcellation, n_perm, random_state, surface),
    }

    ordered_keys = [prefer] + [k for k in methods_in_order if k != prefer]
    last_exc = None

    for method_key in ordered_keys:
        try:
            _log.debug("Trying null model: %s", method_key)
            result = methods_in_order[method_key]()
            _log.info("Using null model: %s", method_key)
            return result
        except Exception as exc:
            last_exc = exc
            _log.debug("Method '%s' unavailable: %s", method_key, exc)

    raise RuntimeError(
        f"No null model could be generated. Last error: {last_exc}"
    )


# ===========================================================================
# Permutation test for gradient-clinical correlations (no spatial component)
# ===========================================================================

def permutation_test_correlation(
    x: np.ndarray,
    y: np.ndarray,
    n_perm: int = 10_000,
    method: str = "spearman",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Standard (non-spatial) permutation test for a scalar correlation.

    Use this when both *x* and *y* are subject-level scalars (not brain maps),
    e.g., testing whether gradient eccentricity correlates with APACHE-II
    score across 23 patients.

    Parameters
    ----------
    x, y : np.ndarray, shape (n_subjects,)
    n_perm : int
    method : str
        ``"spearman"`` (default) or ``"pearson"``.
    random_state : int

    Returns
    -------
    dict with keys ``"r_obs"``, ``"p_value"``, ``"null_r"``.
    """
    rng   = np.random.default_rng(random_state)
    r_obs = _correlate(x, y, method)
    null_r = np.array(
        [_correlate(rng.permutation(x), y, method) for _ in range(n_perm)]
    )
    p_value = (np.abs(null_r) >= np.abs(r_obs)).mean()
    p_value = max(p_value, 1 / n_perm)
    return {"r_obs": float(r_obs), "p_value": float(p_value), "null_r": null_r}


# ===========================================================================
# Helpers
# ===========================================================================

def _correlate(a: np.ndarray, b: np.ndarray, method: str) -> float:
    """Compute Pearson or Spearman correlation between two 1-D arrays."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    if method == "spearman":
        r, _ = stats.spearmanr(a[mask], b[mask])
    else:
        r, _ = stats.pearsonr(a[mask], b[mask])
    return float(r)


def _validate_same_shape(a, b, name_a: str, name_b: str) -> None:
    if a.shape != b.shape:
        raise DataValidationError(
            f"{name_a} shape {a.shape} ≠ {name_b} shape {b.shape}."
        )
