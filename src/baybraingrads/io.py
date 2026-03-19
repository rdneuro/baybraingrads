"""
baybraingrads.io
================
Input/Output utilities for the BayBrainGrads pipeline.

This module provides a single, consistent interface for loading and saving
all data types encountered in the pipeline:

* **Connectivity matrices** (FC from rs-fMRI, SC from dMRI) in NumPy, CSV,
  and BIDS-derivative formats.
* **Surface files** (GIFTI / CIFTI / FreeSurfer) needed for spin permutations
  and surface-based visualisation.
* **Parcellation-label volumes / surfaces** (NIfTI, GIFTI).
* **HippUnfold surface outputs** for the hippocampal gradient module.
* **HCP gradient templates** that serve as the Procrustes alignment target.
* **Clinical variables** from CSV/Excel spreadsheets.
* A convenience function for **batch loading** of multi-subject datasets.

All loading functions return strongly-typed objects (``ConnectivityData``,
``np.ndarray``, ``dict``) with provenance metadata attached, so that
downstream functions know where data came from.

Design note on optional dependencies
--------------------------------------
Heavy neuroimaging libraries (nibabel, nilearn, neurodesk) are imported lazily
inside functions rather than at module level so that the package imports cleanly
even when only NumPy-based functionality is needed.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from baybraingrads.utils import (
    ConnectivityData,
    DataValidationError,
    fisher_z,
    get_logger,
    validate_connectivity,
)

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
PathLike = Union[str, Path]


# ===========================================================================
# Connectivity matrix I/O
# ===========================================================================

def load_connectivity(
    path: PathLike,
    kind: str = "FC",
    subject_id: Optional[str] = None,
    fisher_transform: bool = True,
    log_transform: bool = False,
    diagonal_fill: float = 0.0,
    metadata: Optional[Dict[str, Any]] = None,
) -> ConnectivityData:
    """Load a connectivity matrix from disk and return a :class:`ConnectivityData`.

    Supported formats
    -----------------
    * ``.npy``   — plain NumPy array (single matrix).
    * ``.npz``   — NumPy compressed archive; the primary array must be stored
                   under the key ``"data"`` or be the sole array in the file.
    * ``.csv``   — whitespace-or-comma-delimited text file (no header row).
    * ``.txt``   — same as CSV.
    * ``.tsv``   — tab-delimited (common in BIDS derivatives).

    Parameters
    ----------
    path : str or Path
        File path to the connectivity matrix.
    kind : str
        ``"FC"`` (functional) or ``"SC"`` (structural).  This tag is
        propagated into the returned :class:`ConnectivityData` and used
        downstream by ``gradients.compute_gradients`` to choose appropriate
        defaults (e.g., log-transform for SC).
    subject_id : str, optional
        Subject identifier; inferred from the filename stem if not provided.
    fisher_transform : bool
        If ``True`` and ``kind == "FC"``, apply the Fisher z-transform to all
        off-diagonal elements.  This is the standard pre-processing step before
        averaging FC across runs (Vos de Wael et al., 2020).  Set to ``False``
        if the matrix is already z-transformed.
    log_transform : bool
        If ``True`` and ``kind == "SC"``, apply ``log(1 + x)`` to all elements.
        This is the recommended transform for SIFT2-weighted streamline counts
        (Vos de Wael et al., 2020).  Set to ``False`` if already transformed.
    diagonal_fill : float
        Value to place on the diagonal after all other transforms.  Default is
        0.0, which is the BrainSpace convention for removing self-connectivity
        from the affinity computation.
    metadata : dict, optional
        Additional provenance key-value pairs (TR, parcellation atlas, site…).

    Returns
    -------
    ConnectivityData
        Validated connectivity matrix with metadata attached.

    Examples
    --------
    >>> fc = load_connectivity("sub-01_task-rest_fc.npz", kind="FC")
    >>> sc = load_connectivity("sub-01_dwi_sc.csv", kind="SC", log_transform=True)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Connectivity file not found: {path}")

    _log.info("Loading %s connectivity from %s", kind, path.name)

    # ---- Read raw array ----
    matrix = _read_matrix(path)

    # ---- Transforms ----
    matrix = matrix.astype(float)
    if kind == "FC" and fisher_transform:
        off_diag = ~np.eye(matrix.shape[0], dtype=bool)
        matrix[off_diag] = fisher_z(matrix[off_diag])
        _log.debug("Fisher z-transform applied to FC matrix")
    if kind == "SC" and log_transform:
        matrix = np.log1p(matrix)
        _log.debug("log(1+x) transform applied to SC matrix")

    # ---- Diagonal ----
    np.fill_diagonal(matrix, diagonal_fill)

    # ---- Validate ----
    matrix = validate_connectivity(matrix)

    # ---- Metadata ----
    meta = {
        "source_file": str(path),
        "fisher_transform": fisher_transform,
        "log_transform": log_transform,
        "diagonal_fill": diagonal_fill,
    }
    if metadata:
        meta.update(metadata)

    if subject_id is None:
        subject_id = path.stem.split("_")[0]  # e.g. "sub-01" from BIDS stem

    return ConnectivityData(
        matrix=matrix,
        kind=kind,
        subject_id=subject_id,
        metadata=meta,
    )


def _read_matrix(path: Path) -> np.ndarray:
    """Dispatch matrix reading to the appropriate loader."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    elif suffix == ".npz":
        archive = np.load(path)
        if "data" in archive:
            return archive["data"]
        keys = list(archive.keys())
        if len(keys) == 1:
            return archive[keys[0]]
        raise DataValidationError(
            f"NPZ file has multiple arrays {keys}; cannot infer primary. "
            "Store the matrix under the key 'data'."
        )
    elif suffix in (".csv", ".txt"):
        try:
            return np.loadtxt(path, delimiter=",")
        except ValueError:
            return np.loadtxt(path)          # space-delimited fallback
    elif suffix == ".tsv":
        return np.loadtxt(path, delimiter="\t")
    else:
        raise DataValidationError(
            f"Unsupported connectivity file format: {suffix!r}. "
            "Supported: .npy, .npz, .csv, .txt, .tsv"
        )


def save_connectivity(
    data: ConnectivityData,
    path: PathLike,
    overwrite: bool = False,
) -> Path:
    """Save a :class:`ConnectivityData` to disk.

    The matrix is stored as a ``.npz`` (NumPy compressed archive) with the
    key ``"data"``, and the metadata JSON is written alongside as
    ``<stem>_metadata.json``.

    Parameters
    ----------
    data : ConnectivityData
        Connectivity object to save.
    path : str or Path
        Destination path.  The ``.npz`` suffix is appended if absent.
    overwrite : bool
        If ``False`` (default), raise ``FileExistsError`` when *path* exists.

    Returns
    -------
    Path
        The resolved path to the saved ``.npz`` file.
    """
    path = Path(path).with_suffix(".npz")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Pass overwrite=True to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(path, data=data.matrix)

    meta_path = path.with_name(path.stem + "_metadata.json")
    with open(meta_path, "w") as fh:
        json.dump(
            {"kind": data.kind, "subject_id": data.subject_id, **data.metadata},
            fh,
            indent=2,
            default=str,
        )
    _log.info("Saved %s connectivity → %s", data.kind, path)
    return path


# ===========================================================================
# Batch loading
# ===========================================================================

def load_connectivity_batch(
    paths: Sequence[PathLike],
    kind: str = "FC",
    subject_ids: Optional[Sequence[str]] = None,
    **kwargs,
) -> List[ConnectivityData]:
    """Load multiple connectivity matrices, returning a list of
    :class:`ConnectivityData` objects in the same order as *paths*.

    This is the recommended entry point for loading all n=23 patient matrices
    in one call.

    Parameters
    ----------
    paths : list of str or Path
        Paths to connectivity files.  All files must have the same number of
        parcels.
    kind : str
        ``"FC"`` or ``"SC"`` (applied uniformly to all files).
    subject_ids : list of str, optional
        Subject identifiers in the same order as *paths*.  Inferred from file
        stems if not given.
    **kwargs
        Forwarded verbatim to :func:`load_connectivity` (e.g.,
        ``fisher_transform=False``).

    Returns
    -------
    list of ConnectivityData

    Examples
    --------
    >>> import glob
    >>> paths = sorted(glob.glob("data/fc/*.npz"))
    >>> all_fc = load_connectivity_batch(paths, kind="FC")
    >>> print(len(all_fc), "subjects loaded")
    """
    if subject_ids is not None and len(subject_ids) != len(paths):
        raise DataValidationError(
            "len(subject_ids) must equal len(paths), "
            f"got {len(subject_ids)} vs {len(paths)}."
        )

    results = []
    n_parcels_ref: Optional[int] = None
    for i, p in enumerate(paths):
        sid = subject_ids[i] if subject_ids else None
        cd  = load_connectivity(p, kind=kind, subject_id=sid, **kwargs)
        if n_parcels_ref is None:
            n_parcels_ref = cd.n_parcels
        elif cd.n_parcels != n_parcels_ref:
            raise DataValidationError(
                f"Parcel mismatch: file {i} has {cd.n_parcels} parcels, "
                f"expected {n_parcels_ref} (from first file)."
            )
        results.append(cd)
        _log.debug("[%d/%d] Loaded subject %s", i + 1, len(paths), cd.subject_id)

    _log.info(
        "Batch loaded %d subjects × %d parcels (%s)",
        len(results), n_parcels_ref, kind,
    )
    return results


def stack_connectivity(
    batch: Sequence[ConnectivityData],
    fisher_mean: bool = True,
) -> ConnectivityData:
    """Average a list of :class:`ConnectivityData` objects into a single
    group-mean matrix.

    For FC matrices this performs Fisher-z averaging (the statistically correct
    approach): transform to z, average in z-space, then back-transform to r.
    For SC matrices simple arithmetic mean is used.

    Parameters
    ----------
    batch : list of ConnectivityData
        Same-kind, same-size matrices to average.
    fisher_mean : bool
        If ``True`` (default) and ``kind == "FC"``, use Fisher-z averaging.
        Set to ``False`` when matrices are already in z-space.

    Returns
    -------
    ConnectivityData
        Group-mean matrix.  ``subject_id`` is set to ``"group_mean"``.
    """
    kinds = {c.kind for c in batch}
    if len(kinds) > 1:
        raise DataValidationError("Cannot average FC and SC matrices together.")
    kind = kinds.pop()

    matrices = np.stack([c.matrix for c in batch], axis=0)  # (N, P, P)

    if kind == "FC" and fisher_mean:
        # Matrices may already be Fisher-z — check the range heuristically
        if matrices.max() <= 1.0 and matrices.min() >= -1.0:
            # Looks like Pearson r; transform to z first
            off = ~np.eye(matrices.shape[1], dtype=bool)
            matrices[:, off] = fisher_z(matrices[:, off])
        mean_z = matrices.mean(axis=0)
        # Back-transform
        mean_r = np.tanh(mean_z)
        np.fill_diagonal(mean_r, 0.0)
        matrix = mean_r
    else:
        matrix = matrices.mean(axis=0)

    return ConnectivityData(
        matrix=matrix,
        kind=kind,
        subject_id="group_mean",
        metadata={
            "n_subjects": len(batch),
            "subject_ids": [c.subject_id for c in batch],
            "fisher_mean": fisher_mean,
        },
    )


# ===========================================================================
# Gradient templates
# ===========================================================================

def load_hcp_gradient_template(
    n_parcels: int = 200,
    n_components: int = 3,
    template_dir: Optional[PathLike] = None,
) -> np.ndarray:
    """Load the HCP S1200 gradient template for Procrustes alignment.

    The template is the group-average gradient computed from ~1,113 HCP
    subjects (Margulies et al., 2016) and is the recommended alignment
    target for clinical studies (Vos de Wael et al., 2020).

    Lookup order
    ------------
    1. ``template_dir`` / ``hcp_s1200_gradient_schaefer{n_parcels}.npy``
    2. The ``data/atlases/`` directory shipped with BayBrainGrads.
    3. A hard-coded URL to the BrainSpace data repository on GitHub (requires
       internet access; the file is cached locally after first download).

    Parameters
    ----------
    n_parcels : int
        Number of parcels.  Currently 200 and 400 are supported.
    n_components : int
        Number of gradient components to return.
    template_dir : str or Path, optional
        Override the lookup path.

    Returns
    -------
    np.ndarray, shape (n_parcels, n_components)
        HCP template gradient scores.

    Notes
    -----
    If BrainSpace is installed, this function delegates to
    ``brainspace.datasets.load_gradient`` for the standard template, which
    is the most up-to-date source.
    """
    # Try BrainSpace first — it ships the template
    try:
        from brainspace.datasets import load_gradient as _bs_load_gradient
        template = _bs_load_gradient("fc", join=True, as_array=True)
        if template.shape[0] != n_parcels:
            warnings.warn(
                f"BrainSpace template has {template.shape[0]} parcels but "
                f"{n_parcels} requested.  Interpolation not implemented; "
                "falling back to local/cached file.",
                UserWarning,
            )
        else:
            return template[:, :n_components]
    except (ImportError, Exception):
        pass

    # Local lookup
    search_dirs = []
    if template_dir is not None:
        search_dirs.append(Path(template_dir))
    # Package data directory
    pkg_data = Path(__file__).parent / "data" / "atlases"
    search_dirs.append(pkg_data)

    fname = f"hcp_s1200_gradient_schaefer{n_parcels}.npy"
    for d in search_dirs:
        candidate = d / fname
        if candidate.exists():
            template = np.load(candidate)
            _log.info("Loaded HCP template from %s", candidate)
            return template[:, :n_components]

    # Remote download fallback
    _log.warning(
        "HCP gradient template not found locally. Attempting download … "
        "(This requires an internet connection.)"
    )
    return _download_hcp_template(n_parcels, n_components, pkg_data)


def _download_hcp_template(
    n_parcels: int, n_components: int, cache_dir: Path
) -> np.ndarray:
    """Download the HCP gradient template from the BrainSpace OSF repository."""
    import urllib.request

    _URL = (
        "https://raw.githubusercontent.com/MICA-MNI/BrainSpace/master/"
        "brainspace/datasets/gradients/fc_gradient_{n}parcels.npy"
    ).format(n=n_parcels)

    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"hcp_s1200_gradient_schaefer{n_parcels}.npy"

    _log.info("Downloading HCP template → %s", dest)
    try:
        urllib.request.urlretrieve(_URL, dest)
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not download HCP template from {_URL}.\n"
            "Please download manually and place it in "
            f"'{cache_dir}' as '{dest.name}'."
        ) from exc

    template = np.load(dest)
    return template[:, :n_components]


# ===========================================================================
# Surface geometry I/O
# ===========================================================================

def load_surface(
    path: PathLike,
    surface_type: str = "midthickness",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a cortical or hippocampal surface from a GIFTI or FreeSurfer file.

    Returns the (vertices, faces) pair used by spin-permutation generators
    (neuromaps, BrainSpace) and surface-based visualisation (surfplot).

    Parameters
    ----------
    path : str or Path
        Path to a GIFTI (``.surf.gii``) or FreeSurfer surface file
        (``lh.midthickness``, ``rh.pial``, etc.).
    surface_type : str
        Informational tag (``"pial"``, ``"white"``, ``"midthickness"``,
        ``"inflated"``, ``"sphere"``).

    Returns
    -------
    vertices : np.ndarray, shape (n_vertices, 3)
        XYZ coordinates of surface vertices in mm.
    faces : np.ndarray, shape (n_faces, 3)
        Triangular face indices (0-based).

    Notes
    -----
    Requires ``nibabel`` (GIFTI support) or ``nibabel`` + ``vtk`` (FreeSurfer).
    Install via ``pip install nibabel``.
    """
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError("nibabel is required for surface loading: pip install nibabel") from e

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Surface file not found: {path}")

    suffix = "".join(path.suffixes).lower()

    if ".surf.gii" in suffix or ".gii" in suffix:
        img = nib.load(path)
        vertices = img.darrays[0].data.astype(float)
        faces    = img.darrays[1].data.astype(int)
    else:
        # FreeSurfer binary surface format
        vertices, faces = nib.freesurfer.read_geometry(str(path))
        vertices = vertices.astype(float)
        faces    = faces.astype(int)

    _log.debug(
        "Loaded %s surface: %d vertices, %d faces",
        surface_type, len(vertices), len(faces),
    )
    return vertices, faces


def load_label_surface(
    path: PathLike,
    background_label: int = 0,
) -> np.ndarray:
    """Load a surface parcellation label file (GIFTI label or FreeSurfer annot).

    Parameters
    ----------
    path : str or Path
        Path to a ``.label.gii`` GIFTI file or a FreeSurfer ``.annot`` file.
    background_label : int
        Value used to mark medial-wall / background vertices.  These are
        excluded from statistical analyses but kept in the array for indexing.

    Returns
    -------
    np.ndarray, shape (n_vertices,)
        Integer parcel label per vertex (0 = background/medial wall).
    """
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError("nibabel is required: pip install nibabel") from e

    path = Path(path)
    suffix = "".join(path.suffixes).lower()

    if ".label.gii" in suffix or ".gii" in suffix:
        img    = nib.load(path)
        labels = img.darrays[0].data.astype(int)
    elif ".annot" in suffix:
        labels, _, _ = nib.freesurfer.read_annot(str(path))
    else:
        raise DataValidationError(
            f"Unsupported label format: {suffix!r}. "
            "Supported: .label.gii, .annot"
        )
    _log.debug("Loaded label surface: %d vertices, %d unique labels",
               len(labels), len(np.unique(labels)))
    return labels


# ===========================================================================
# NIfTI parcellation volumes
# ===========================================================================

def load_parcellation_volume(path: PathLike) -> Tuple[np.ndarray, Any]:
    """Load a NIfTI parcellation volume and return the label array plus
    the nibabel image (for affine / header access).

    Parameters
    ----------
    path : str or Path
        Path to a NIfTI-1 or NIfTI-2 file (``.nii`` or ``.nii.gz``).

    Returns
    -------
    labels : np.ndarray
        Integer voxel labels (shape: spatial dims of the image).
    img : nibabel image
        Full nibabel image object (useful for affine / header).
    """
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError("nibabel is required: pip install nibabel") from e

    path = Path(path)
    img    = nib.load(str(path))
    labels = np.asarray(img.dataobj, dtype=int)
    _log.debug("Loaded parcellation volume %s, shape %s", path.name, labels.shape)
    return labels, img


# ===========================================================================
# Clinical variables
# ===========================================================================

def load_clinical_variables(
    path: PathLike,
    subject_col: str = "subject_id",
    sep: str = ",",
) -> "pd.DataFrame":
    """Load a clinical/demographic spreadsheet into a pandas DataFrame.

    The table is indexed on *subject_col* so that rows can be looked up by
    subject identifier and merged with gradient metrics.

    Parameters
    ----------
    path : str or Path
        Path to a CSV, TSV, or Excel file.
    subject_col : str
        Column name to use as the DataFrame index.
    sep : str
        Delimiter for CSV/TSV files (ignored for Excel).

    Returns
    -------
    pd.DataFrame
        Clinical data indexed by subject ID.

    Examples
    --------
    >>> clin = load_clinical_variables("covid_icu_clinical.csv",
    ...                                subject_col="subject_id")
    >>> print(clin[["apache2_score", "icu_los_days"]].head())
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required: pip install pandas") from e

    path = Path(path)
    if path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=sep)

    if subject_col not in df.columns:
        raise DataValidationError(
            f"Column '{subject_col}' not found in {path.name}. "
            f"Available columns: {list(df.columns)}"
        )
    df = df.set_index(subject_col)
    _log.info(
        "Loaded clinical data: %d subjects, %d variables from %s",
        len(df), len(df.columns), path.name,
    )
    return df


# ===========================================================================
# HippUnfold output loading
# ===========================================================================

def load_hippunfold_surfaces(
    hippunfold_dir: PathLike,
    subject_id: str,
    hemi: str = "both",
    surface: str = "midthickness",
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load HippUnfold unfolded hippocampal surfaces for one subject.

    Assumes the standard HippUnfold BIDS-derivative directory layout::

        hippunfold_dir/
          sub-{subject_id}/
            surf/
              sub-{subject_id}_hemi-L_space-unfolded_den-2mm_{surface}.surf.gii
              sub-{subject_id}_hemi-R_space-unfolded_den-2mm_{surface}.surf.gii

    Parameters
    ----------
    hippunfold_dir : str or Path
        Root of the HippUnfold output directory.
    subject_id : str
        Subject label (without the ``sub-`` prefix).
    hemi : str
        ``"L"``, ``"R"``, or ``"both"`` (default).
    surface : str
        ``"midthickness"`` (default), ``"inner"``, or ``"outer"``.

    Returns
    -------
    dict mapping hemisphere key → (vertices, faces)
        Keys are ``"L"`` and/or ``"R"``.
    """
    hippunfold_dir = Path(hippunfold_dir)
    surf_dir       = hippunfold_dir / f"sub-{subject_id}" / "surf"

    if not surf_dir.exists():
        raise FileNotFoundError(
            f"HippUnfold surf directory not found: {surf_dir}"
        )

    hemis = ["L", "R"] if hemi == "both" else [hemi.upper()]
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for h in hemis:
        fname = (
            f"sub-{subject_id}_hemi-{h}_space-unfolded"
            f"_den-2mm_{surface}.surf.gii"
        )
        fpath = surf_dir / fname
        if not fpath.exists():
            # Attempt alternate naming convention
            alt = surf_dir / f"sub-{subject_id}_hemi-{h}_{surface}.surf.gii"
            if alt.exists():
                fpath = alt
            else:
                warnings.warn(
                    f"HippUnfold surface not found: {fpath.name}. "
                    "Skipping this hemisphere.",
                    UserWarning,
                )
                continue
        out[h] = load_surface(fpath, surface_type=surface)
        _log.debug("Loaded HippUnfold %s hemi-%s surface", surface, h)

    if not out:
        raise FileNotFoundError(
            f"No HippUnfold surfaces found for sub-{subject_id} in {surf_dir}."
        )
    return out


def load_hippunfold_subfield_labels(
    hippunfold_dir: PathLike,
    subject_id: str,
    hemi: str = "both",
) -> Dict[str, np.ndarray]:
    """Load HippUnfold subfield segmentation labels (CA1-4, DG, Sub).

    Follows the same directory convention as :func:`load_hippunfold_surfaces`.

    Returns
    -------
    dict mapping hemisphere key → np.ndarray, shape (n_vertices,)
        Integer subfield label per vertex.
    """
    hippunfold_dir = Path(hippunfold_dir)
    surf_dir       = hippunfold_dir / f"sub-{subject_id}" / "surf"
    hemis = ["L", "R"] if hemi == "both" else [hemi.upper()]
    out: Dict[str, np.ndarray] = {}

    for h in hemis:
        # HippUnfold label convention (v1.3+)
        for fname_pattern in [
            f"sub-{subject_id}_hemi-{h}_space-unfolded_den-2mm_label-subfields_atlas-bigbrain.label.gii",
            f"sub-{subject_id}_hemi-{h}_label-subfields.label.gii",
        ]:
            candidate = surf_dir / fname_pattern
            if candidate.exists():
                out[h] = load_label_surface(candidate)
                _log.debug("Loaded HippUnfold subfield labels hemi-%s", h)
                break
        else:
            warnings.warn(
                f"HippUnfold subfield labels not found for sub-{subject_id} hemi-{h}.",
                UserWarning,
            )
    return out


# ===========================================================================
# Gradient result persistence
# ===========================================================================

def save_gradient_result(
    result: "GradientResult",
    directory: PathLike,
    prefix: str = "",
    overwrite: bool = False,
) -> Path:
    """Save a :class:`~baybraingrads.utils.GradientResult` to *directory*.

    Three files are written:

    * ``{prefix}gradients.npy`` — gradient scores array, shape (P, K).
    * ``{prefix}lambdas.npy``   — eigenvalues / variance array, shape (K,).
    * ``{prefix}metadata.json`` — all provenance metadata.

    Parameters
    ----------
    result : GradientResult
    directory : str or Path
    prefix : str, optional
        File-name prefix, e.g. ``"sub-01_"`` to produce ``sub-01_gradients.npy``.
    overwrite : bool
        Overwrite existing files if ``True``.

    Returns
    -------
    Path
        The output directory path.
    """
    from baybraingrads.utils import GradientResult  # local import avoids circular

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    g_path = directory / f"{prefix}gradients.npy"
    l_path = directory / f"{prefix}lambdas.npy"
    m_path = directory / f"{prefix}metadata.json"

    for p in (g_path, l_path, m_path):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists; pass overwrite=True to replace.")

    np.save(g_path, result.gradients)
    np.save(l_path, result.lambdas)

    meta = {
        "subject_id": result.subject_id,
        "n_components": result.n_components,
        "n_parcels": result.n_parcels,
        "alignment": result.alignment,
        "kernel": result.kernel,
        "approach": result.approach,
        "sparsity": result.sparsity,
        **result.metadata,
    }
    with open(m_path, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)

    _log.info("Saved GradientResult → %s", directory)
    return directory


def load_gradient_result(
    directory: PathLike,
    prefix: str = "",
) -> "GradientResult":
    """Load a :class:`~baybraingrads.utils.GradientResult` previously saved
    by :func:`save_gradient_result`.

    Parameters
    ----------
    directory : str or Path
    prefix : str, optional
        Must match the prefix used when saving.

    Returns
    -------
    GradientResult
    """
    from baybraingrads.utils import GradientResult

    directory = Path(directory)
    g_path = directory / f"{prefix}gradients.npy"
    l_path = directory / f"{prefix}lambdas.npy"
    m_path = directory / f"{prefix}metadata.json"

    for p in (g_path, l_path, m_path):
        if not p.exists():
            raise FileNotFoundError(f"Expected file not found: {p}")

    gradients = np.load(g_path)
    lambdas   = np.load(l_path)

    with open(m_path) as fh:
        meta = json.load(fh)

    return GradientResult(
        gradients     = gradients,
        lambdas       = lambdas,
        n_components  = meta.pop("n_components"),
        alignment     = meta.pop("alignment"),
        kernel        = meta.pop("kernel"),
        approach      = meta.pop("approach"),
        sparsity      = meta.pop("sparsity"),
        subject_id    = meta.pop("subject_id", None),
        metadata      = meta,
    )
