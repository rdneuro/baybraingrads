"""
baybraingrads.utils
===================
Shared infrastructure used across every sub-module:

* Structured logging with colour and level control.
* Custom exception hierarchy.
* Core dataclasses that carry pipeline results together with their provenance.
* Input validation helpers.
* Reproducibility utilities (random seed management).
* Lightweight progress-reporting wrappers around tqdm.

Nothing in this module depends on any other BayBrainGrads sub-module, so it is
always safe to import first and is imported at package ``__init__`` time.
"""

from __future__ import annotations

import logging
import os
import random
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Optional dependency: tqdm for progress bars
# ---------------------------------------------------------------------------
try:
    from tqdm.auto import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

# ---------------------------------------------------------------------------
# Optional dependency: colorlog for coloured console output
# ---------------------------------------------------------------------------
try:
    import colorlog
    _HAS_COLORLOG = True
except ImportError:
    _HAS_COLORLOG = False


# ===========================================================================
# Logging
# ===========================================================================

_LOGGER_NAME = "baybraingrads"
_DEFAULT_LEVEL = logging.INFO


def get_logger(name: str = _LOGGER_NAME, level: int = _DEFAULT_LEVEL) -> logging.Logger:
    """Return (and configure once) the BayBrainGrads root logger.

    Parameters
    ----------
    name : str
        Logger name.  Sub-modules should use ``get_logger(__name__)`` so that
        their messages are hierarchically routed.
    level : int
        Logging level.  Default is ``logging.INFO``.  Use
        ``logging.DEBUG`` for verbose pipeline tracing.

    Returns
    -------
    logging.Logger
        Configured logger instance.

    Examples
    --------
    >>> from baybraingrads.utils import get_logger
    >>> log = get_logger(__name__)
    >>> log.info("Gradient computation started")
    """
    logger = logging.getLogger(name)
    if logger.handlers:          # already configured
        logger.setLevel(level)
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler()
    handler.setLevel(level)

    if _HAS_COLORLOG:
        fmt = colorlog.ColoredFormatter(
            "%(log_color)s%(levelname)-8s%(reset)s "
            "%(cyan)s%(name)s%(reset)s │ %(message)s",
            log_colors={
                "DEBUG":    "white",
                "INFO":     "green",
                "WARNING":  "yellow",
                "ERROR":    "red",
                "CRITICAL": "bold_red",
            },
        )
    else:
        fmt = logging.Formatter(
            "%(levelname)-8s %(name)s │ %(message)s"
        )

    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


_log = get_logger(_LOGGER_NAME)


# ===========================================================================
# Exception hierarchy
# ===========================================================================

class BayBrainGradsError(Exception):
    """Base exception for all BayBrainGrads errors."""


class DataValidationError(BayBrainGradsError):
    """Raised when input data fail shape, dtype, or value checks."""


class ParcellationError(BayBrainGradsError):
    """Raised when parcellation metadata is inconsistent or missing."""


class GradientAlignmentError(BayBrainGradsError):
    """Raised when Procrustes alignment fails or produces degenerate results."""


class BayesianModelError(BayBrainGradsError):
    """Raised when a PyMC model encounters sampling issues (divergences, etc.)."""


class NormativeModelError(BayBrainGradsError):
    """Raised when normative Z-score computation encounters issues."""


# ===========================================================================
# Reproducibility
# ===========================================================================

def set_random_seed(seed: int = 42) -> None:
    """Set random seeds for NumPy, Python's ``random``, and (if present) PyMC / JAX.

    Call once at the top of your analysis script to guarantee reproducibility
    across runs.

    Parameters
    ----------
    seed : int
        Integer seed.  The default 42 is used throughout the documentation
        examples, but any fixed integer gives reproducible results.

    Examples
    --------
    >>> import baybraingrads as bbg
    >>> bbg.set_random_seed(2024)
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import pymc as pm                           # noqa: F401
        import pytensor
        pytensor.config.deterministic = True
        _log.debug("PyMC/Pytensor deterministic mode enabled (seed=%d)", seed)
    except ImportError:
        pass

    try:
        import jax
        jax.config.update("jax_default_prng_impl", "threefry2x32")
        _log.debug("JAX PRNG set to threefry2x32")
    except ImportError:
        pass

    _log.info("Random seeds fixed to %d", seed)


# ===========================================================================
# Core dataclasses
# ===========================================================================

@dataclass
class ConnectivityData:
    """Container for a connectivity matrix and its metadata.

    This is the common input format for ``gradients.compute_gradients`` and
    ``scfc.compute_coupling``.

    Attributes
    ----------
    matrix : np.ndarray, shape (n_parcels, n_parcels)
        Symmetric connectivity matrix.  For FC: Fisher-z-transformed Pearson
        correlation matrix (already averaged across runs if applicable).  For
        SC: SIFT2-weighted streamline counts, log-transformed.
    kind : str
        One of ``"FC"`` (functional connectivity) or ``"SC"`` (structural).
    n_parcels : int
        Number of parcels.  Auto-derived from ``matrix.shape[0]``.
    subject_id : str, optional
        Subject identifier, used for output file naming.
    metadata : dict
        Free-form provenance dictionary (TR, parcellation atlas version,
        preprocessing pipeline name, etc.).
    """
    matrix: np.ndarray
    kind: str                                   # "FC" or "SC"
    subject_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.matrix.ndim != 2:
            raise DataValidationError(
                f"Connectivity matrix must be 2-D, got shape {self.matrix.shape}"
            )
        r, c = self.matrix.shape
        if r != c:
            raise DataValidationError(
                f"Connectivity matrix must be square, got {r}×{c}"
            )
        if self.kind not in ("FC", "SC"):
            raise DataValidationError(
                f"kind must be 'FC' or 'SC', got '{self.kind}'"
            )
        # Warn (not error) if matrix is not symmetric — common pre-processing slip
        if not np.allclose(self.matrix, self.matrix.T, atol=1e-6, rtol=0):
            warnings.warn(
                "Connectivity matrix is not exactly symmetric; symmetrising "
                "by averaging with its transpose.",
                UserWarning,
                stacklevel=2,
            )
            self.matrix = (self.matrix + self.matrix.T) / 2.0

    @property
    def n_parcels(self) -> int:
        return self.matrix.shape[0]


@dataclass
class GradientResult:
    """Container for gradient computation output.

    Produced by ``gradients.compute_gradients`` and consumed by
    ``metrics.network_metrics``, ``null_models.*``, ``scfc.compute_coupling``,
    ``bayesian.*``, and ``viz.*``.

    Attributes
    ----------
    gradients : np.ndarray, shape (n_parcels, n_components)
        Gradient scores after Procrustes alignment.
    lambdas : np.ndarray, shape (n_components,)
        Eigenvalues (diffusion map) or variance explained (PCA) for each
        component — used to draw the scree plot.
    n_components : int
        Number of gradient components retained.
    alignment : str
        Whether Procrustes alignment was performed (``"hcp_template"``,
        ``"group_average"``, or ``"none"``).
    kernel : str
        Affinity kernel used (``"normalized_angle"`` or ``"cosine"``).
    approach : str
        Dimensionality reduction approach (``"dm"`` diffusion maps,
        ``"le"`` Laplacian eigenmaps, ``"pca"``).
    sparsity : float
        Sparsity threshold applied (fraction of connections *retained* per row,
        e.g., 0.10 means the top 10 % are kept).
    subject_id : str, optional
        Propagated from the input ``ConnectivityData``.
    metadata : dict
        Provenance metadata merged from the input and the computation.
    """
    gradients: np.ndarray
    lambdas: np.ndarray
    n_components: int
    alignment: str
    kernel: str
    approach: str
    sparsity: float
    subject_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_parcels(self) -> int:
        return self.gradients.shape[0]

    @property
    def variance_explained(self) -> np.ndarray:
        """Fraction of total variance explained by each component.

        For diffusion maps this is normalised eigenvalue magnitude; for PCA it
        is the standard fraction of total variance.
        """
        total = self.lambdas.sum()
        return self.lambdas / total if total > 0 else self.lambdas.copy()

    def as_dataframe(self):
        """Return gradient scores as a pandas DataFrame with parcel labels."""
        import pandas as pd
        cols = [f"G{i+1}" for i in range(self.n_components)]
        return pd.DataFrame(self.gradients, columns=cols)


@dataclass
class GradientMetrics:
    """Network-level and parcel-level summary metrics computed from a
    :class:`GradientResult`.

    Produced by ``metrics.network_metrics`` and used by ``bayesian.*`` and
    ``viz.*``.

    Attributes
    ----------
    eccentricity : np.ndarray, shape (n_parcels,)
        Euclidean distance of each parcel from the gradient-space centroid
        (origin of the aligned space).  Higher values indicate more extreme
        specialisation (Park et al., 2021, eLife).
    within_network_dispersion : dict[str, float]
        Mean Euclidean distance of parcels to their network centroid for each
        Yeo network.  Captures internal heterogeneity of the network in
        gradient space (Bethlehem et al., 2020).
    between_network_dispersion : np.ndarray, shape (n_networks, n_networks)
        Euclidean distance between network centroids.  Reflects functional
        differentiation.
    network_centroids : dict[str, np.ndarray]
        Mean gradient coordinates (shape: n_components) per Yeo network.
    gradient_range : np.ndarray, shape (n_components,)
        Max − min per gradient component — a global measure of cortical
        hierarchy span.
    network_labels : list[str]
        Ordered list of Yeo network names whose indices index the arrays above.
    """
    eccentricity: np.ndarray
    within_network_dispersion: Dict[str, float]
    between_network_dispersion: np.ndarray
    network_centroids: Dict[str, np.ndarray]
    gradient_range: np.ndarray
    network_labels: List[str]

    def summary_table(self):
        """Return a pandas DataFrame summarising per-network metrics."""
        import pandas as pd
        rows = []
        for net in self.network_labels:
            rows.append({
                "network": net,
                "within_dispersion": self.within_network_dispersion[net],
                "centroid_G1": self.network_centroids[net][0],
                "centroid_G2": self.network_centroids[net][1]
                               if len(self.network_centroids[net]) > 1 else np.nan,
            })
        return pd.DataFrame(rows).set_index("network")


@dataclass
class NullDistribution:
    """Container for a set of null/surrogate maps used in spatial statistics.

    Produced by all functions in ``null_models`` and consumed by
    ``metrics.spin_p``, ``scfc.*``, and ``viz.*``.

    Attributes
    ----------
    surrogate_maps : np.ndarray, shape (n_perm, n_parcels) or
                     (n_perm, n_parcels, n_components)
        Null (surrogate) gradient maps.
    method : str
        Null-model method used: ``"spin"``, ``"msr"``, ``"brainsmash"``, or
        ``"eigenstrapping"``.
    n_perm : int
        Number of permutations / surrogates generated.
    seed : int
        Random seed used — critical for reproducibility.
    metadata : dict
        Method-specific parameters (e.g., smoothing kernel FWHM for
        eigenstrapping, lag-distance bins for BrainSMASH).
    """
    surrogate_maps: np.ndarray
    method: str
    n_perm: int
    seed: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def p_value(
        self,
        observed: np.ndarray,
        alternative: str = "two-sided",
    ) -> np.ndarray:
        """Compute spatial-autocorrelation-corrected p-values.

        Compares an observed statistic (shape: n_parcels) against the null
        distribution along axis 0 (permutations).

        Parameters
        ----------
        observed : np.ndarray, shape (n_parcels,)
            Observed test statistic per parcel.
        alternative : str
            ``"two-sided"`` (default), ``"greater"``, or ``"less"``.

        Returns
        -------
        np.ndarray, shape (n_parcels,)
            Empirical p-values.
        """
        surr = self.surrogate_maps  # (n_perm, n_parcels)
        if surr.ndim != 2:
            raise DataValidationError(
                "p_value() requires surrogate_maps of shape (n_perm, n_parcels). "
                "For multi-component surrogates, slice to one component first."
            )
        if alternative == "greater":
            return ((surr >= observed).sum(0) + 1) / (self.n_perm + 1)
        elif alternative == "less":
            return ((surr <= observed).sum(0) + 1) / (self.n_perm + 1)
        else:  # two-sided
            return ((np.abs(surr) >= np.abs(observed)).sum(0) + 1) / (self.n_perm + 1)


# ===========================================================================
# Validation helpers
# ===========================================================================

def validate_connectivity(matrix: np.ndarray, n_parcels: Optional[int] = None) -> np.ndarray:
    """Validate and symmetrise a connectivity matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Candidate connectivity matrix.
    n_parcels : int, optional
        If given, check that ``matrix.shape[0] == n_parcels``.

    Returns
    -------
    np.ndarray
        Validated (and possibly symmetrised) matrix.
    """
    if not isinstance(matrix, np.ndarray):
        matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise DataValidationError(f"Expected 2-D array, got {matrix.ndim}-D.")
    r, c = matrix.shape
    if r != c:
        raise DataValidationError(f"Matrix must be square, got {r}×{c}.")
    if n_parcels is not None and r != n_parcels:
        raise DataValidationError(
            f"Expected {n_parcels}×{n_parcels} matrix, got {r}×{c}."
        )
    if not np.allclose(matrix, matrix.T, atol=1e-5):
        warnings.warn("Matrix not symmetric — symmetrising.", UserWarning, stacklevel=2)
        matrix = (matrix + matrix.T) / 2.0
    if not np.isfinite(matrix).all():
        raise DataValidationError("Matrix contains NaN or Inf values.")
    return matrix


def validate_parcellation_assignment(
    labels: np.ndarray,
    n_parcels: int,
    label_name: str = "labels",
) -> np.ndarray:
    """Check that a parcel-assignment vector has correct length and dtype.

    Parameters
    ----------
    labels : array-like, shape (n_parcels,)
        Integer or string labels assigning each parcel to a network/group.
    n_parcels : int
        Expected length.
    label_name : str
        Name used in error messages.

    Returns
    -------
    np.ndarray
        Validated labels array.
    """
    labels = np.asarray(labels)
    if labels.shape[0] != n_parcels:
        raise DataValidationError(
            f"{label_name} length {labels.shape[0]} ≠ n_parcels {n_parcels}."
        )
    return labels


def check_symmetric(matrix: np.ndarray, tol: float = 1e-6) -> bool:
    """Return ``True`` if *matrix* is symmetric within *tol*."""
    return bool(np.allclose(matrix, matrix.T, atol=tol))


def fisher_z(r: np.ndarray) -> np.ndarray:
    """Apply Fisher z-transform: ``0.5 * ln((1+r)/(1-r))``.

    Clips values to ±0.9999 to avoid ±∞ on the diagonal.
    """
    r_clipped = np.clip(r, -0.9999, 0.9999)
    return np.arctanh(r_clipped)


def fisher_z_inv(z: np.ndarray) -> np.ndarray:
    """Inverse Fisher z-transform: ``tanh(z)``."""
    return np.tanh(z)


# ===========================================================================
# Progress bar wrapper
# ===========================================================================

def progress_bar(iterable, desc: str = "", total: Optional[int] = None, **kwargs):
    """Wrap *iterable* in a tqdm progress bar if tqdm is installed.

    If tqdm is not available, falls back to a plain iterator and logs
    the description at DEBUG level.

    Parameters
    ----------
    iterable : iterable
        Object to iterate over.
    desc : str
        Label shown next to the progress bar.
    total : int, optional
        Total number of iterations (inferred from ``len`` if not given).
    **kwargs
        Extra keyword arguments forwarded to ``tqdm``.
    """
    if _HAS_TQDM:
        return _tqdm(iterable, desc=desc, total=total, **kwargs)
    _log.debug("Starting: %s", desc)
    return iterable


# ===========================================================================
# Timing context-manager
# ===========================================================================

class Timer:
    """Simple wall-clock timer as a context manager.

    Usage::

        with Timer("Gradient computation") as t:
            result = compute_gradients(fc)
        print(f"Finished in {t.elapsed:.2f} s")
    """

    def __init__(self, label: str = "", logger: Optional[logging.Logger] = None) -> None:
        self.label   = label
        self._logger = logger or _log
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._start  = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self.elapsed = time.perf_counter() - self._start
        self._logger.info(
            "%s completed in %.2f s", self.label or "Operation", self.elapsed
        )


# ===========================================================================
# File-path helpers
# ===========================================================================

def ensure_dir(path: Union[str, Path]) -> Path:
    """Create *path* (including parents) if it does not exist, then return it."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_save(array: np.ndarray, path: Union[str, Path], **kwargs) -> None:
    """Save *array* to *path* using ``np.save`` or ``np.savez_compressed``.

    The parent directory is created automatically.  ``.npy`` suffix uses
    ``np.save``; all other suffixes (including ``.npz``) use
    ``np.savez_compressed``.

    Parameters
    ----------
    array : np.ndarray
        Data to save.
    path : str or Path
        Destination path.
    **kwargs
        Additional keyword arrays forwarded to ``np.savez_compressed``
        when saving ``.npz`` files.
    """
    p = Path(path)
    ensure_dir(p.parent)
    if p.suffix == ".npy":
        np.save(p, array)
    else:
        np.savez_compressed(p.with_suffix(".npz"), data=array, **kwargs)
    _log.debug("Saved %s → %s", array.shape, p)


# ===========================================================================
# Cohen's d effect size
# ===========================================================================

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's d between two 1-D arrays.

    Uses pooled standard deviation (Student's formula).  Suitable for
    reporting alongside permutation-test p-values in gradient studies.

    Parameters
    ----------
    a, b : np.ndarray
        1-D arrays of observations.

    Returns
    -------
    float
        Cohen's d.  Positive when ``mean(a) > mean(b)``.
    """
    n_a, n_b = len(a), len(b)
    mean_a, mean_b = np.mean(a), np.mean(b)
    pooled_std = np.sqrt(
        ((n_a - 1) * np.var(a, ddof=1) + (n_b - 1) * np.var(b, ddof=1))
        / (n_a + n_b - 2)
    )
    if pooled_std == 0:
        return 0.0
    return float((mean_a - mean_b) / pooled_std)
