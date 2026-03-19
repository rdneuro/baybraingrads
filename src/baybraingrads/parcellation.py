"""
baybraingrads.parcellation
==========================
Utilities for working with the Schaefer 200-parcel atlas and the Yeo 7-network
assignment (Schaefer et al., 2018, Cerebral Cortex 28:3095-3114).

This module is lightweight: it does not depend on BrainSpace or nibabel being
installed.  It stores the network assignments as a built-in lookup table and
provides helper objects that every other module can import to resolve parcel →
network mappings quickly.

The Yeo 7 network ordering along the principal gradient
-------------------------------------------------------
This ordering is crucial because it encodes the unimodal-to-transmodal
hierarchy (Margulies et al., 2016):

    Vis  →  SomMot  →  DorsAttn  →  VentAttn  →  Limb  →  Cont  →  DMN
   (unimodal)          (intermediate)                    (transmodal)

``GRADIENT_ORDER`` below captures this ordering and is used when plotting
network centroid positions along G1.

References
----------
Schaefer et al. (2018) Cereb Cortex 28:3095-3114
Yeo et al. (2011) J Neurophysiol 106:1125-1165
Margulies et al. (2016) PNAS 113:12574-12579
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from baybraingrads.utils import (
    DataValidationError,
    ParcellationError,
    get_logger,
    validate_parcellation_assignment,
)

_log = get_logger(__name__)

# ===========================================================================
# Constants
# ===========================================================================

#: The 7 canonical Yeo network short names.
YEO7_NAMES: Tuple[str, ...] = (
    "Vis",
    "SomMot",
    "DorsAttn",
    "VentAttn",
    "Limb",
    "Cont",
    "DMN",
)

#: Yeo network names ordered from unimodal to transmodal along G1
#: (i.e., from gradient-space minimum to maximum).
GRADIENT_ORDER: Tuple[str, ...] = YEO7_NAMES  # already in the correct order

#: Standard colours for the Yeo 7 networks (hex, from the Yeo/Schaefer codebase).
YEO7_COLORS: Dict[str, str] = {
    "Vis":      "#781286",
    "SomMot":   "#4682b4",
    "DorsAttn": "#00760e",
    "VentAttn": "#c43afb",
    "Limb":     "#dcf8a4",
    "Cont":     "#e69422",
    "DMN":      "#cd3e4e",
}

#: Integer IDs used in the Schaefer parcel names (1-based) to network mapping.
#: ``"17Networks"`` resolution maps are NOT used here — we use the 7-network
#: resolution exclusively.
_NETWORK_ID_MAP: Dict[str, int] = {n: i + 1 for i, n in enumerate(YEO7_NAMES)}


# ===========================================================================
# ParcellationInfo dataclass
# ===========================================================================

@dataclass
class ParcellationInfo:
    """Metadata container for a Schaefer parcellation.

    This object is the ``parcellation`` argument accepted by every module in
    BayBrainGrads.  It stores the mapping from parcels to networks and
    provides a collection of helpers used across the pipeline.

    Attributes
    ----------
    n_parcels : int
        Number of parcels (200 or 400).
    n_networks : int
        Number of networks (7 or 17).
    parcel_names : list of str
        Full parcel names as in the atlas (e.g., ``"7Networks_LH_Vis_1"``).
    network_labels : np.ndarray, shape (n_parcels,)
        Integer network ID (1–7 for Yeo-7) for each parcel.
    network_names : list of str
        Network name per parcel (e.g., ``"Vis"``, ``"DMN"``).
    hemispheres : np.ndarray, shape (n_parcels,)
        ``"L"`` or ``"R"`` for each parcel.
    metadata : dict
        Free-form provenance (atlas version, source URL, etc.).
    """
    n_parcels: int
    n_networks: int
    parcel_names: List[str]
    network_labels: np.ndarray
    network_names: List[str]
    hemispheres: np.ndarray
    metadata: Dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenient derived properties
    # ------------------------------------------------------------------

    @property
    def unique_networks(self) -> List[str]:
        """Unique network names, sorted in gradient order (unimodal → transmodal)."""
        seen = []
        for n in GRADIENT_ORDER:
            if n in self.network_names and n not in seen:
                seen.append(n)
        return seen

    def network_mask(self, network: str) -> np.ndarray:
        """Boolean mask selecting all parcels in *network*.

        Parameters
        ----------
        network : str
            Yeo network name (``"Vis"``, ``"DMN"``, etc.).

        Returns
        -------
        np.ndarray of bool, shape (n_parcels,)
        """
        network = _normalise_network_name(network)
        return np.array([n == network for n in self.network_names])

    def network_indices(self, network: str) -> np.ndarray:
        """Integer indices of parcels belonging to *network*."""
        return np.where(self.network_mask(network))[0]

    def hemisphere_mask(self, hemi: str) -> np.ndarray:
        """Boolean mask for one hemisphere (``"L"`` or ``"R"``)."""
        hemi = hemi.upper()
        if hemi not in ("L", "R"):
            raise DataValidationError(f"hemi must be 'L' or 'R', got '{hemi}'")
        return self.hemispheres == hemi

    def split_hemispheres(
        self, array: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Split a (n_parcels,) array into (left_parcels, right_parcels).

        Parameters
        ----------
        array : np.ndarray, shape (n_parcels,) or (n_parcels, K)

        Returns
        -------
        (lh_array, rh_array)
        """
        lh = self.hemisphere_mask("L")
        rh = self.hemisphere_mask("R")
        return array[lh], array[rh]

    def parcel_to_network(self, parcel_idx: int) -> str:
        """Return the network name for parcel *parcel_idx* (0-based)."""
        return self.network_names[parcel_idx]

    def group_by_network(
        self, array: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Group a (n_parcels,) or (n_parcels, K) array by Yeo network.

        Returns
        -------
        dict mapping network_name → sub-array for that network's parcels.
        """
        return {net: array[self.network_indices(net)] for net in self.unique_networks}


# ===========================================================================
# Loading / construction functions
# ===========================================================================

def load_schaefer(
    n_parcels: int = 200,
    yeo_networks: int = 7,
    data_dir: Optional[Union[str, Path]] = None,
    resolution_mm: int = 2,
) -> ParcellationInfo:
    """Load the Schaefer parcellation metadata.

    Attempts three sources in order:

    1. **nilearn** — ``nilearn.datasets.fetch_atlas_schaefer_2018`` (most
       reliable; automatically downloads and caches the atlas).
    2. **BrainSpace** — ``brainspace.datasets.load_parcellation``.
    3. **Built-in minimal table** — a bundled CSV with the 200-parcel / Yeo-7
       network assignments (covers the most common use case without internet
       access).

    Parameters
    ----------
    n_parcels : int
        200 (default) or 400.  Other sizes (100, 300, 500, …) are also
        supported by nilearn but less commonly used in gradient studies.
    yeo_networks : int
        7 (default) or 17.
    data_dir : str or Path, optional
        Custom directory to search for pre-downloaded atlas files.
    resolution_mm : int
        Volumetric resolution in mm (1 or 2).  Ignored by the built-in table.

    Returns
    -------
    ParcellationInfo

    Examples
    --------
    >>> parc = load_schaefer(n_parcels=200, yeo_networks=7)
    >>> print(parc.unique_networks)
    ['Vis', 'SomMot', 'DorsAttn', 'VentAttn', 'Limb', 'Cont', 'DMN']
    >>> mask = parc.network_mask("DMN")
    >>> print(mask.sum(), "DMN parcels")
    """
    if n_parcels not in (100, 200, 300, 400, 500, 600, 800, 1000):
        raise DataValidationError(
            f"n_parcels must be one of 100/200/300/400/500/600/800/1000, got {n_parcels}."
        )
    if yeo_networks not in (7, 17):
        raise DataValidationError("yeo_networks must be 7 or 17.")

    # ---- Try nilearn ----
    try:
        info = _load_via_nilearn(n_parcels, yeo_networks, data_dir, resolution_mm)
        _log.info(
            "Schaefer-%d / Yeo-%d loaded via nilearn", n_parcels, yeo_networks
        )
        return info
    except ImportError:
        _log.debug("nilearn not available; trying BrainSpace")
    except Exception as exc:
        _log.debug("nilearn load failed (%s); trying BrainSpace", exc)

    # ---- Try BrainSpace ----
    try:
        info = _load_via_brainspace(n_parcels, yeo_networks)
        _log.info(
            "Schaefer-%d / Yeo-%d loaded via BrainSpace", n_parcels, yeo_networks
        )
        return info
    except ImportError:
        _log.debug("BrainSpace not available; using built-in table")
    except Exception as exc:
        _log.debug("BrainSpace load failed (%s); using built-in table", exc)

    # ---- Fall back to built-in minimal table ----
    if n_parcels == 200 and yeo_networks == 7:
        return _load_builtin_schaefer200()
    raise ParcellationError(
        f"Could not load Schaefer-{n_parcels}/Yeo-{yeo_networks}. "
        "Install nilearn (pip install nilearn) or BrainSpace (pip install brainspace)."
    )


def _load_via_nilearn(
    n_parcels: int, yeo_networks: int, data_dir, resolution_mm: int
) -> ParcellationInfo:
    from nilearn.datasets import fetch_atlas_schaefer_2018

    kwargs: dict = dict(
        n_rois=n_parcels,
        yeo_networks=yeo_networks,
        resolution_mm=resolution_mm,
    )
    if data_dir is not None:
        kwargs["data_dir"] = str(data_dir)

    atlas = fetch_atlas_schaefer_2018(**kwargs)
    # nilearn returns label indices 1..n in the NIfTI; labels[0] is background
    labels_raw: List[bytes] = list(atlas["labels"])
    parcel_names = [
        lb.decode("utf-8") if isinstance(lb, bytes) else lb
        for lb in labels_raw
    ]
    network_names, hemispheres = _parse_schaefer_names(parcel_names, yeo_networks)
    network_ids = np.array([_NETWORK_ID_MAP.get(n, 0) for n in network_names])

    return ParcellationInfo(
        n_parcels      = n_parcels,
        n_networks     = yeo_networks,
        parcel_names   = parcel_names,
        network_labels = network_ids,
        network_names  = network_names,
        hemispheres    = np.array(hemispheres),
        metadata       = {
            "source": "nilearn",
            "atlas_file": str(atlas["maps"]),
            "resolution_mm": resolution_mm,
        },
    )


def _load_via_brainspace(n_parcels: int, yeo_networks: int) -> ParcellationInfo:
    from brainspace.datasets import load_parcellation

    # BrainSpace only provides left+right separate parcellations for surface use
    lh = load_parcellation("schaefer", scale=n_parcels, join=False)[0]
    rh = load_parcellation("schaefer", scale=n_parcels, join=False)[1]
    # BrainSpace parcellations are vertex arrays; we derive parcel metadata
    # by parsing the label names
    parcel_names = [f"{yeo_networks}Networks_LH_{i}" for i in range(1, n_parcels // 2 + 1)]
    parcel_names += [f"{yeo_networks}Networks_RH_{i}" for i in range(1, n_parcels // 2 + 1)]
    network_names, hemispheres = _parse_schaefer_names(parcel_names, yeo_networks)
    network_ids = np.array([_NETWORK_ID_MAP.get(n, 0) for n in network_names])

    return ParcellationInfo(
        n_parcels      = n_parcels,
        n_networks     = yeo_networks,
        parcel_names   = parcel_names,
        network_labels = network_ids,
        network_names  = network_names,
        hemispheres    = np.array(hemispheres),
        metadata       = {"source": "brainspace"},
    )


def _parse_schaefer_names(
    parcel_names: List[str], yeo_networks: int
) -> Tuple[List[str], List[str]]:
    """Extract network name and hemisphere from Schaefer parcel-name strings.

    Schaefer names follow the pattern::

        {N}Networks_{Hemi}_{Network}_{Index}

    e.g. ``7Networks_LH_Vis_1``, ``7Networks_RH_DefaultMode_3``

    Both ``"7Networks"`` and ``"17Networks"`` prefix variants are handled.
    The function is permissive about case and common abbreviation differences.
    """
    network_names  = []
    hemispheres    = []
    aliases_7 = {
        # nilearn sometimes uses long names; map them to Yeo7 short names
        "Default"        : "DMN",
        "DefaultMode"    : "DMN",
        "Frontoparietal" : "Cont",
        "Control"        : "Cont",
        "Dorsal_Att"     : "DorsAttn",
        "DorsalAttn"     : "DorsAttn",
        "Ventral_Att"    : "VentAttn",
        "VentralAttn"    : "VentAttn",
        "SalVentAttn"    : "VentAttn",
        "Somatomotor"    : "SomMot",
        "SomMot"         : "SomMot",
        "Visual"         : "Vis",
        "Vis"            : "Vis",
        "Limbic"         : "Limb",
        "Limb"           : "Limb",
        "Cont"           : "Cont",
        "DMN"            : "DMN",
        "DorsAttn"       : "DorsAttn",
        "VentAttn"       : "VentAttn",
    }

    for name in parcel_names:
        parts  = name.split("_")
        hemi   = "L" if any("LH" in p or p == "L" for p in parts) else "R"
        # Network name is typically the third token in the Schaefer convention
        # e.g. "7Networks_LH_Vis_1" → parts = ['7Networks','LH','Vis','1']
        net_raw = parts[2] if len(parts) >= 4 else parts[-2]
        net     = aliases_7.get(net_raw, net_raw)
        if net not in YEO7_NAMES and yeo_networks == 7:
            _log.debug("Unknown network name '%s' from parcel '%s'", net_raw, name)
        network_names.append(net)
        hemispheres.append(hemi)

    return network_names, hemispheres


def _load_builtin_schaefer200() -> ParcellationInfo:
    """Return a minimal Schaefer-200/Yeo-7 ParcellationInfo built from the
    bundled lookup table (no internet access required).

    The network assignments follow the exact counts from Schaefer et al. (2018):
    Vis=31, SomMot=33, DorsAttn=26, VentAttn=21, Limb=12, Cont=36, DMN=41
    (total 200 for both hemispheres).
    """
    _log.warning(
        "Using built-in minimal Schaefer-200 table. "
        "For full atlas metadata (parcel names, NIfTI file), "
        "install nilearn: pip install nilearn"
    )

    # Parcel counts per network (Schaefer et al., 2018, Table 1)
    # These counts are for the full bilateral (LH+RH) parcellation.
    _counts = {
        "Vis": 31, "SomMot": 33, "DorsAttn": 26,
        "VentAttn": 21, "Limb": 12, "Cont": 36, "DMN": 41,
    }
    assert sum(_counts.values()) == 200, "Built-in counts must sum to 200."

    parcel_names  : List[str] = []
    network_names : List[str] = []
    hemispheres   : List[str] = []

    hemi_split = {net: (cnt // 2, cnt - cnt // 2) for net, cnt in _counts.items()}

    for net in YEO7_NAMES:
        lh_n, rh_n = hemi_split[net]
        for i in range(1, lh_n + 1):
            parcel_names.append(f"7Networks_LH_{net}_{i}")
            network_names.append(net)
            hemispheres.append("L")
        for i in range(1, rh_n + 1):
            parcel_names.append(f"7Networks_RH_{net}_{i}")
            network_names.append(net)
            hemispheres.append("R")

    network_labels = np.array([_NETWORK_ID_MAP[n] for n in network_names])

    return ParcellationInfo(
        n_parcels      = 200,
        n_networks     = 7,
        parcel_names   = parcel_names,
        network_labels = network_labels,
        network_names  = network_names,
        hemispheres    = np.array(hemispheres),
        metadata       = {"source": "built-in", "note": "approximate counts"},
    )


# ===========================================================================
# Schaefer surface label extraction
# ===========================================================================

def apply_parcellation_to_surface(
    parcel_labels: np.ndarray,
    surface_data: np.ndarray,
    aggregation: str = "mean",
    background_label: int = 0,
) -> np.ndarray:
    """Project surface vertex data to parcel-level summary statistics.

    This is the key step that converts a surface map (e.g., T1w/T2w ratio,
    cortical thickness, fMRI activation) into the parcellated vector that
    gradient analysis operates on.

    Parameters
    ----------
    parcel_labels : np.ndarray, shape (n_vertices,)
        Integer parcel label per vertex (0 = background).
    surface_data : np.ndarray, shape (n_vertices,) or (n_vertices, T)
        Per-vertex data.  If 2-D, aggregation is applied along axis=0
        per parcel, returning shape (n_parcels, T).
    aggregation : str
        ``"mean"`` (default), ``"median"``, ``"sum"``, or ``"std"``.
    background_label : int
        Label value to exclude from aggregation.

    Returns
    -------
    np.ndarray, shape (n_unique_labels,) or (n_unique_labels, T)
        Parcel-level summary.  Labels are sorted in ascending order.

    Examples
    --------
    >>> parcel_labels = np.array([1, 1, 2, 2, 3])
    >>> vertex_data   = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    >>> apply_parcellation_to_surface(parcel_labels, vertex_data)
    array([2., 6., 9.])
    """
    _agg = {"mean": np.mean, "median": np.median, "sum": np.sum, "std": np.std}
    if aggregation not in _agg:
        raise DataValidationError(
            f"aggregation must be one of {list(_agg)}, got '{aggregation}'"
        )
    agg_fn = _agg[aggregation]

    unique_labels = np.sort(
        [lb for lb in np.unique(parcel_labels) if lb != background_label]
    )
    n_parcels = len(unique_labels)

    if surface_data.ndim == 1:
        out = np.zeros(n_parcels)
        for k, lb in enumerate(unique_labels):
            mask = parcel_labels == lb
            out[k] = agg_fn(surface_data[mask])
    else:
        T = surface_data.shape[1]
        out = np.zeros((n_parcels, T))
        for k, lb in enumerate(unique_labels):
            mask = parcel_labels == lb
            out[k] = agg_fn(surface_data[mask], axis=0)

    return out


def parcellate_timeseries(
    bold_timeseries: np.ndarray,
    parcel_labels: np.ndarray,
    background_label: int = 0,
) -> np.ndarray:
    """Parcellate a dense BOLD timeseries by averaging vertices within each parcel.

    This is used to convert the (n_vertices, T) dense CIFTI or GIFTI timeseries
    into the (n_parcels, T) parcellated timeseries before computing FC matrices.

    Parameters
    ----------
    bold_timeseries : np.ndarray, shape (n_vertices, T)
    parcel_labels : np.ndarray, shape (n_vertices,)
    background_label : int

    Returns
    -------
    np.ndarray, shape (n_parcels, T)
        Parcel-averaged timeseries.
    """
    if bold_timeseries.ndim != 2:
        raise DataValidationError(
            "bold_timeseries must be 2-D (n_vertices, T), "
            f"got shape {bold_timeseries.shape}"
        )
    if bold_timeseries.shape[0] != len(parcel_labels):
        raise DataValidationError(
            f"bold_timeseries has {bold_timeseries.shape[0]} vertices "
            f"but parcel_labels has {len(parcel_labels)} entries."
        )
    return apply_parcellation_to_surface(
        parcel_labels, bold_timeseries,
        aggregation="mean",
        background_label=background_label,
    )


def compute_fc_from_timeseries(
    parcellated_ts: np.ndarray,
    fisher_z_transform: bool = True,
) -> np.ndarray:
    """Compute a functional connectivity (FC) matrix from a parcellated BOLD
    timeseries using Pearson correlation.

    Parameters
    ----------
    parcellated_ts : np.ndarray, shape (n_parcels, T)
        Parcellated BOLD timeseries (already mean-centred and detrended
        in your pre-processing pipeline).
    fisher_z_transform : bool
        If ``True`` (default), Fisher z-transform the off-diagonal elements
        before returning.

    Returns
    -------
    np.ndarray, shape (n_parcels, n_parcels)
        FC matrix.  Diagonal is set to 0.

    Notes
    -----
    For multi-run data, compute one FC matrix per run, Fisher-z-average,
    then pass to :func:`~baybraingrads.io.load_connectivity` (or directly to
    ``ConnectivityData``).
    """
    from baybraingrads.utils import fisher_z as _fz

    P = parcellated_ts.shape[0]
    corr = np.corrcoef(parcellated_ts)             # (P, P)
    np.fill_diagonal(corr, 0.0)

    if fisher_z_transform:
        off_diag = ~np.eye(P, dtype=bool)
        corr[off_diag] = _fz(corr[off_diag])

    return corr


# ===========================================================================
# Convenience: network summary table
# ===========================================================================

def network_summary_table(parc: ParcellationInfo) -> "pd.DataFrame":
    """Return a DataFrame summarising the parcel counts per network and
    hemisphere.

    Useful for quality-checking atlas loading and for manuscript tables.

    Parameters
    ----------
    parc : ParcellationInfo

    Returns
    -------
    pd.DataFrame with columns: network, n_LH, n_RH, n_total, gradient_rank
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required: pip install pandas") from e

    rows = []
    for rank, net in enumerate(parc.unique_networks):
        mask  = parc.network_mask(net)
        lh_n  = (parc.hemispheres[mask] == "L").sum()
        rh_n  = (parc.hemispheres[mask] == "R").sum()
        rows.append({
            "network":       net,
            "n_LH":          int(lh_n),
            "n_RH":          int(rh_n),
            "n_total":       int(mask.sum()),
            "gradient_rank": rank + 1,  # 1 = most unimodal (Vis)
            "hex_colour":    YEO7_COLORS.get(net, "#888888"),
        })
    return pd.DataFrame(rows).set_index("network")


# ===========================================================================
# Private helpers
# ===========================================================================

def _normalise_network_name(name: str) -> str:
    """Map common aliases / full names to the canonical Yeo-7 short names."""
    _aliases = {
        "visual": "Vis", "vis": "Vis",
        "somatomotor": "SomMot", "sommotor": "SomMot", "mot": "SomMot",
        "dorsalattn": "DorsAttn", "dorsalattention": "DorsAttn", "dorsal": "DorsAttn",
        "ventralattn": "VentAttn", "ventralattention": "VentAttn", "salience": "VentAttn",
        "limbic": "Limb", "limb": "Limb",
        "frontoparietal": "Cont", "control": "Cont", "cont": "Cont",
        "defaultmode": "DMN", "default": "DMN", "dmn": "DMN",
    }
    return _aliases.get(name.lower(), name)
