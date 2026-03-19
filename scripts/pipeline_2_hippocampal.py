#!/usr/bin/env python3
# =============================================================================
# PIPELINE 2 — ALINHAMENTO DE GRADIENTES HIPOCAMPAIS EM PACIENTES COVID-ICU
# HippUnfold / HippoMaps ↔ Gradientes Corticais (BrainSpace)
#
# COORTE: N=23 COVID-ICU — SEM CONTROLES INTERNOS
# REFERÊNCIA NORMATIVA: ds000221 (n=36 saudáveis)
# PARCELAS: Schaefer-200 (córtex) + superfície HippUnfold (hipocampo)
# BIBLIOTECA: baybraingrads — API auditada do código-fonte
# =============================================================================

import glob
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from scipy.linalg import orthogonal_procrustes
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings("ignore")

import baybraingrads as bbg
from baybraingrads import io, gradients, metrics, null_models
from baybraingrads import scfc, bayesian, normative, hippocampal, graph, ml, viz
from baybraingrads.parcellation import load_schaefer
from baybraingrads.hippocampal import (
    HippocampalSurface, HippocampalGradientResult, JointCorticalHippocampalResult,
    load_hippunfold_surface, load_hippomaps_reference,
    compute_hippocampal_gradients, joint_cortical_hippocampal_gradients,
    hippocampal_subfield_profile, anterior_posterior_range,
    cohort_hippocampal_metrics,
)

# =============================================================================
# 0. CONFIGURAÇÃO
# =============================================================================

ROOT = Path("/mnt/nvme1n1p1/sars_cov_2_project")

CFG = dict(
    # ── Matrizes de conectividade ──────────────────────────────────────────────
    # Layout: {dir}/{sub-XX}/connectivity_correlation_fisherz.npy
    covid_fc_dir    = ROOT / "data" / "proc" / "matrices" / "sarscov2"  / "fc" / "schaefer200",
    covid_sc_dir    = ROOT / "data" / "proc" / "matrices" / "sarscov2"  / "sc" / "schaefer200",
    norm_fc_dir     = ROOT / "data" / "proc" / "matrices" / "ds000221"  / "fc" / "schaefer200",
    norm_sc_dir     = ROOT / "data" / "proc" / "matrices" / "ds000221"  / "sc" / "schaefer200",

    # ── Timeseries Schaefer-200 ────────────────────────────────────────────────
    # Layout sarscov2: {dir}/{sub-XX}/timeseries.npy
    covid_schaefer_ts_dir = ROOT / "data" / "proc" / "ts_schaefer200" / "sarscov2" / "v4",
    # Layout ds000221: timeseries.npy vive no mesmo subdir das matrizes FC
    norm_schaefer_ts_dir  = ROOT / "data" / "proc" / "matrices" / "ds000221" / "fc" / "schaefer200",

    # ── HippUnfold (superfícies) ───────────────────────────────────────────────
    hippunfold_dir      = ROOT / "data" / "output" / "unfold" / "sarscov2" / "v1",
    norm_hippunfold_dir = ROOT / "data" / "output" / "unfold" / "ds000221" / "v1",

    # ── Timeseries hipocampais (geradas por generate_hipp_timeseries.py) ───────
    # Layout: {dir}/{sub-XX}/{sub-XX}_hemi-{L|R}_hipp_ts.npy
    hipp_ts_covid_dir   = ROOT / "data" / "proc" / "hipp_ts" / "sarscov2" / "v1",
    hipp_ts_norm_dir    = ROOT / "data" / "proc" / "hipp_ts" / "ds000221" / "ds_v1",

    # ── HippoMaps (None = usa o pacote hippomaps se instalado) ────────────────
    hippomaps_data_dir  = None,

    # ── Clínica ───────────────────────────────────────────────────────────────
    clinical_csv    = ROOT / "data" / "input" / "clinical_sars" / "clinical_variables.csv",

    # ── Saídas ────────────────────────────────────────────────────────────────
    output_dir      = ROOT / "data" / "proc" / "baybraingrads" / "pipe_hipp" / "output" / "v1",
    figures_dir     = ROOT / "data" / "proc" / "baybraingrads" / "pipe_hipp" / "output" / "v1" / "figures",
    tables_dir      = ROOT / "data" / "proc" / "baybraingrads" / "pipe_hipp" / "output" / "v1" / "tables",

    # ── Coorte ────────────────────────────────────────────────────────────────
    n_covid         = 23,
    n_norm          = 36,

    # ── Parcelas ──────────────────────────────────────────────────────────────
    n_parcels       = 200,
    n_networks      = 7,

    # ── Gradientes corticais ──────────────────────────────────────────────────
    n_components    = 3,
    kernel          = "normalized_angle",
    approach        = "dm",
    sparsity        = 0.10,
    alpha           = 0.5,

    # ── Gradientes hipocampais ────────────────────────────────────────────────
    n_hipp_components = 3,
    hipp_kernel       = "normalized_angle",
    hipp_sparsity     = 0.10,

    # ── Hemisférios / subfields ───────────────────────────────────────────────
    hemispheres     = ["L", "R"],
    subfields       = ["SUB", "CA1", "CA2", "CA3", "CA4", "DG"],

    # ── Modelos nulos ─────────────────────────────────────────────────────────
    n_spin          = 5000,
    n_moran         = 2000,

    # ── Bayesiano ─────────────────────────────────────────────────────────────
    draws           = 2000,
    tune            = 1000,
    chains          = 4,
    target_accept   = 0.95,

    # ── ML ────────────────────────────────────────────────────────────────────
    cv_outer        = 5,
    cv_inner        = 5,
    cv_repeats      = 100,
    n_perm_ml       = 1000,
    random_seed     = 42,
)

# Criar diretórios de saída
for d in [CFG["output_dir"], CFG["figures_dir"], CFG["tables_dir"]]:
    Path(d).mkdir(parents=True, exist_ok=True)
for sub in ["hippocampal", "cortical", "joint", "normative",
            "graph", "ml", "bayesian", "surrogates"]:
    (CFG["output_dir"] / sub).mkdir(exist_ok=True)

np.random.seed(CFG["random_seed"])

# ── IDs dos sujeitos ──────────────────────────────────────────────────────────
COVID_SUBJECT_IDS = [f"sub-{i:02d}" for i in range(1, 25) if i != 21]   # 23 sujeitos
NORM_SUBJECT_IDS  = [
    "sub-010003", "sub-010006", "sub-010016", "sub-010028", "sub-010032",
    "sub-010034", "sub-010039", "sub-010043", "sub-010047", "sub-010049",
    "sub-010059", "sub-010067", "sub-010091", "sub-010092", "sub-010165",
    "sub-010183", "sub-010200", "sub-010227", "sub-010231", "sub-010243",
    "sub-010244", "sub-010246", "sub-010254", "sub-010271", "sub-010276",
    "sub-010278", "sub-010282", "sub-010283", "sub-010288", "sub-010296",
    "sub-010302", "sub-010303", "sub-010304", "sub-010306", "sub-010310",
    "sub-010317",
]   # 36 sujeitos

assert len(COVID_SUBJECT_IDS) == CFG["n_covid"], \
    f"COVID: esperado {CFG['n_covid']}, obtido {len(COVID_SUBJECT_IDS)}"
assert len(NORM_SUBJECT_IDS)  == CFG["n_norm"], \
    f"Norm: esperado {CFG['n_norm']}, obtido {len(NORM_SUBJECT_IDS)}"

# =============================================================================
# FUNÇÕES UTILITÁRIAS
# =============================================================================

def _load_fc_matrix(subject_id: str, fc_dir: Path) -> np.ndarray:
    """
    Carrega a matriz FC (200×200) de um sujeito.

    Layout: {fc_dir}/{subject_id}/connectivity_correlation_fisherz.npy
    """
    path = fc_dir / subject_id / "connectivity_correlation_fisherz.npy"
    if path.exists():
        return np.load(str(path))
    # Fallback: pasta flat (sub-XX.npy) — compatibilidade com versões antigas
    flat = fc_dir / f"{subject_id}.npy"
    if flat.exists():
        return np.load(str(flat))
    raise FileNotFoundError(
        f"Matriz FC não encontrada para {subject_id}.\n"
        f"  Esperado em: {path}"
    )


def _load_sc_matrix(subject_id: str, sc_dir: Path) -> np.ndarray:
    """
    Carrega a matriz SC SIFT2 (200×200) de um sujeito.

    Layout: {sc_dir}/{subject_id}/connectivity_sift2.npy
    """
    path = sc_dir / subject_id / "connectivity_sift2.npy"
    if path.exists():
        return np.load(str(path))
    flat = sc_dir / f"{subject_id}.npy"
    if flat.exists():
        return np.load(str(flat))
    raise FileNotFoundError(
        f"Matriz SC não encontrada para {subject_id}.\n"
        f"  Esperado em: {path}"
    )


def _load_schaefer_ts(subject_id: str, ts_root: Path) -> np.ndarray:
    """
    Carrega timeseries Schaefer-200 (T', 200) para um sujeito.

    sarscov2:  {ts_root}/{subject_id}/timeseries.npy
    ds000221:  {ts_root}/{subject_id}/timeseries.npy  (dentro do dir de matrizes FC)
    """
    path = ts_root / subject_id / "timeseries.npy"
    if path.exists():
        return np.load(str(path))
    raise FileNotFoundError(
        f"Timeseries Schaefer-200 não encontrada para {subject_id}.\n"
        f"  Esperado em: {path}"
    )


def _load_hipp_ts(subject_id: str, hemi: str, ts_dir: Path) -> np.ndarray:
    """
    Carrega timeseries hipocampal (T', V_hipp) de um sujeito.

    Layout: {ts_dir}/{subject_id}/{subject_id}_hemi-{hemi}_hipp_ts.npy
    """
    path = ts_dir / subject_id / f"{subject_id}_hemi-{hemi}_hipp_ts.npy"
    if path.exists():
        return np.load(str(path))
    raise FileNotFoundError(
        f"Timeseries hipocampal não encontrada.\n"
        f"  Esperado em: {path}\n"
        f"  Execute generate_hipp_timeseries.py antes deste pipeline."
    )


def _load_batch_fc(subject_ids: list, fc_dir: Path) -> list:
    """Carrega FC para uma lista de sujeitos → List[ConnectivityData]."""
    paths = []
    for sid in subject_ids:
        p = fc_dir / sid / "connectivity_correlation_fisherz.npy"
        if not p.exists():
            raise FileNotFoundError(f"FC não encontrada: {p}")
        paths.append(p)
    return io.load_connectivity_batch(
        paths            = paths,
        kind             = "FC",
        fisher_transform = False,   # já está em Fisher-z
        diagonal_fill    = 0.0,
    )


def _load_batch_sc(subject_ids: list, sc_dir: Path) -> list:
    """Carrega SC para uma lista de sujeitos → List[ConnectivityData]."""
    paths = []
    for sid in subject_ids:
        p = sc_dir / sid / "connectivity_sift2.npy"
        if not p.exists():
            raise FileNotFoundError(f"SC não encontrada: {p}")
        paths.append(p)
    return io.load_connectivity_batch(
        paths            = paths,
        kind             = "SC",
        log_transform    = True,    # log(1+x) para contagens SIFT2
        fisher_transform = False,
        diagonal_fill    = 0.0,
    )


def _compute_hc_cortical_fc(hipp_ts: np.ndarray,
                              cort_ts: np.ndarray,
                              fisher_z: bool = True) -> np.ndarray:
    """
    FC hipocampal→cortical (V_hipp, 200) por correlação de Pearson vetorizada.
    hipp_ts: (T, V_hipp),  cort_ts: (T, 200)
    """
    h = (hipp_ts - hipp_ts.mean(0)) / (hipp_ts.std(0) + 1e-12)
    c = (cort_ts - cort_ts.mean(0)) / (cort_ts.std(0) + 1e-12)
    T = h.shape[0]
    fc = (h.T @ c) / T   # (V_hipp, 200)
    if fisher_z:
        fc = np.arctanh(np.clip(fc, -0.9999, 0.9999))
    return fc


def _procrustes_disparity(A: np.ndarray, B: np.ndarray) -> float:
    """RMSE de Procrustes após alinhamento ortogonal de A → B."""
    if A.shape != B.shape:
        return float("nan")
    R, _ = orthogonal_procrustes(A, B)
    return float(np.sqrt(np.mean((A @ R - B) ** 2)))


def _cohens_dz_bootstrap(z_vec: np.ndarray, n_boot: int = 5000,
                          ci: float = 0.95, seed: int = 42) -> dict:
    """Cohen's d_z = mean(Z) / SD(Z) com CI bootstrap percentil."""
    rng   = np.random.default_rng(seed)
    n     = len(z_vec)
    d_obs = z_vec.mean() / (z_vec.std(ddof=1) + 1e-12)
    boots = [z_vec[rng.integers(0, n, n)].mean() /
             (z_vec[rng.integers(0, n, n)].std(ddof=1) + 1e-12)
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"d": float(d_obs), "d_lower": float(lo), "d_upper": float(hi)}

# =============================================================================
# 1. CARREGAMENTO DOS DADOS
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 1 — Carregando FC corticais e superfícies HippUnfold")
print("="*70)

parc = load_schaefer(n_parcels=CFG["n_parcels"])
yeo_assignment = parc.network_assignment   # (200,) int 1–7

# ── Matrizes FC / SC ──────────────────────────────────────────────────────────
print("  Carregando matrizes FC/SC ...")
covid_fc_batch = _load_batch_fc(COVID_SUBJECT_IDS, CFG["covid_fc_dir"])
covid_sc_batch = _load_batch_sc(COVID_SUBJECT_IDS, CFG["covid_sc_dir"])
norm_fc_batch  = _load_batch_fc(NORM_SUBJECT_IDS,  CFG["norm_fc_dir"])
# SC normativo: nem todos têm SIFT2 (alguns sub só têm count) — tenta graciosamente
try:
    norm_sc_batch  = _load_batch_sc(NORM_SUBJECT_IDS,  CFG["norm_sc_dir"])
except FileNotFoundError as e:
    print(f"  ⚠ SC normativo ausente para alguns sujeitos: {e}")
    norm_sc_batch = None

covid_fc_mean_cd = io.stack_connectivity(covid_fc_batch, fisher_mean=True)
norm_fc_mean_cd  = io.stack_connectivity(norm_fc_batch,  fisher_mean=True)

print(f"  ✓ COVID-19 FC: {len(covid_fc_batch)} sujeitos × {CFG['n_parcels']} parcelas")
print(f"  ✓ Normativo FC: {len(norm_fc_batch)} sujeitos × {CFG['n_parcels']} parcelas")

# ── Superfícies HippUnfold ────────────────────────────────────────────────────
print("  Carregando superfícies HippUnfold — COVID-ICU ...")
covid_surfaces = {}
for sid in COVID_SUBJECT_IDS:
    covid_surfaces[sid] = {}
    for hemi in CFG["hemispheres"]:
        covid_surfaces[sid][hemi] = load_hippunfold_surface(
            subject_dir  = CFG["hippunfold_dir"],
            subject_id   = sid,
            hemisphere   = hemi,
            surface_type = "midthickness",
            resolution   = "0p5mm",
        )

print("  Carregando superfícies HippUnfold — normativo ...")
norm_surfaces = {}
for sid in NORM_SUBJECT_IDS:
    norm_surfaces[sid] = {}
    for hemi in CFG["hemispheres"]:
        norm_surfaces[sid][hemi] = load_hippunfold_surface(
            subject_dir  = CFG["norm_hippunfold_dir"],
            subject_id   = sid,
            hemisphere   = hemi,
            surface_type = "midthickness",
            resolution   = "0p5mm",
        )

# ── HippoMaps ─────────────────────────────────────────────────────────────────
hippomaps_maps = {}
for hemi in CFG["hemispheres"]:
    hippomaps_maps[hemi] = {}
    for map_name in ["fc_gradient_ap", "fc_gradient_pd",
                     "t1t2_myelin", "bigbrain_intensity", "thickness"]:
        hippomaps_maps[hemi][map_name] = load_hippomaps_reference(
            map_name  = map_name,
            hemisphere = hemi,
            data_dir  = CFG["hippomaps_data_dir"],
        )

# ── Variáveis clínicas ────────────────────────────────────────────────────────
clinical_df = pd.read_csv(CFG["clinical_csv"])
assert len(clinical_df) == CFG["n_covid"], \
    f"CSV clínico: {len(clinical_df)} linhas, esperado {CFG['n_covid']}"
y_sofa     = clinical_df["sofa"].values
y_apache   = clinical_df["apache2"].values
y_ventdays = clinical_df["mech_vent_days"].values

print(f"\n  ✓ COVID-ICU superfícies: {len(covid_surfaces)} sujeitos")
print(f"  ✓ Normativo superfícies:  {len(norm_surfaces)} sujeitos")

# =============================================================================
# 2. GRADIENTES HIPOCAMPAIS POR SUJEITO
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 2 — Gradientes Hipocampais por Sujeito")
print("="*70)

def _compute_subject_hipp_grad(sid: str, hemi: str,
                                hipp_ts_dir: Path,
                                cort_ts_root: Path,
                                surface: HippocampalSurface,
                                reference_gradients=None) -> HippocampalGradientResult:
    """Calcula gradiente hipocampal de um sujeito/hemisfério."""
    hipp_ts = _load_hipp_ts(sid, hemi, hipp_ts_dir)          # (T', V_hipp)
    cort_ts = _load_schaefer_ts(sid, cort_ts_root)            # (T', 200)

    if hipp_ts.shape[0] != cort_ts.shape[0]:
        raise ValueError(
            f"{sid} [{hemi}]: T' mismatch "
            f"hipp={hipp_ts.shape[0]} cort={cort_ts.shape[0]}. "
            "Verifique N_SCANS_SKIP em generate_hipp_timeseries.py."
        )

    hc_fc = _compute_hc_cortical_fc(hipp_ts, cort_ts, fisher_z=True)

    return compute_hippocampal_gradients(
        hc_cortical_fc      = hc_fc,
        surface             = surface,
        n_components        = CFG["n_hipp_components"],
        kernel              = CFG["hipp_kernel"],
        sparsity            = CFG["hipp_sparsity"],
        alpha               = CFG["alpha"],
        random_state        = CFG["random_seed"],
        reference_gradients = reference_gradients,
    )

# ── Template normativo ────────────────────────────────────────────────────────
print("  Calculando gradientes hipocampais normativos (n=36) ...")
norm_hipp_grads = {}
for sid in NORM_SUBJECT_IDS:
    norm_hipp_grads[sid] = {}
    for hemi in CFG["hemispheres"]:
        norm_hipp_grads[sid][hemi] = _compute_subject_hipp_grad(
            sid              = sid,
            hemi             = hemi,
            hipp_ts_dir      = CFG["hipp_ts_norm_dir"],
            cort_ts_root     = CFG["norm_schaefer_ts_dir"],
            surface          = norm_surfaces[sid][hemi],
            reference_gradients = None,
        )

norm_hipp_template = {}
for hemi in CFG["hemispheres"]:
    stk = np.stack([norm_hipp_grads[sid][hemi].gradients for sid in NORM_SUBJECT_IDS])
    norm_hipp_template[hemi] = stk.mean(axis=0)   # (V_hipp, K)

# ── Gradientes COVID-ICU alinhados ao template normativo ─────────────────────
print("  Calculando gradientes hipocampais COVID-ICU (n=23) ...")
covid_hipp_grads = {}
for sid in COVID_SUBJECT_IDS:
    covid_hipp_grads[sid] = {}
    for hemi in CFG["hemispheres"]:
        covid_hipp_grads[sid][hemi] = _compute_subject_hipp_grad(
            sid              = sid,
            hemi             = hemi,
            hipp_ts_dir      = CFG["hipp_ts_covid_dir"],
            cort_ts_root     = CFG["covid_schaefer_ts_dir"],
            surface          = covid_surfaces[sid][hemi],
            reference_gradients = norm_hipp_template[hemi],
        )

print(f"  ✓ V_hipp: {covid_hipp_grads[COVID_SUBJECT_IDS[0]]['L'].n_vertices} vértices/hemisfério")

# =============================================================================
# 3. SCORES DE ALINHAMENTO AP/PD + Z-SCORES NORMATIVOS
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 3 — Alinhamento AP/PD e Z-scores Normativos")
print("="*70)

# Métricas de coorte COVID-ICU
covid_hipp_metrics = {}
for hemi in CFG["hemispheres"]:
    covid_hipp_metrics[hemi] = cohort_hippocampal_metrics(
        results  = [covid_hipp_grads[sid][hemi] for sid in COVID_SUBJECT_IDS],
        surfaces = [covid_surfaces[sid][hemi]   for sid in COVID_SUBJECT_IDS],
    )
    covid_hipp_metrics[hemi]["subject_id"] = COVID_SUBJECT_IDS
    covid_hipp_metrics[hemi].to_csv(
        CFG["output_dir"] / "hippocampal" / f"covid_hipp_metrics_{hemi}.csv",
        index=False)
    print(f"  ✓ [{hemi}] AP corr COVID: "
          f"{covid_hipp_metrics[hemi]['G1_ap_correlation'].mean():.3f}")

# Métricas normativas
norm_hipp_metrics = {}
for hemi in CFG["hemispheres"]:
    norm_hipp_metrics[hemi] = cohort_hippocampal_metrics(
        results  = [norm_hipp_grads[sid][hemi] for sid in NORM_SUBJECT_IDS],
        surfaces = [norm_surfaces[sid][hemi]   for sid in NORM_SUBJECT_IDS],
    )
    print(f"  ✓ [{hemi}] AP corr normativo: "
          f"{norm_hipp_metrics[hemi]['G1_ap_correlation'].mean():.3f}")

# Z-scores de alinhamento AP
align_z_scores = {}
for hemi in CFG["hemispheres"]:
    covid_ap = np.array([
        covid_hipp_grads[sid][hemi].ap_gradient_correlation or 0.0
        for sid in COVID_SUBJECT_IDS
    ])   # (23,)
    norm_ap  = norm_hipp_metrics[hemi]["G1_ap_correlation"].values   # (36,)

    ref_mean = np.array([np.nanmean(norm_ap)])
    ref_std  = np.clip(np.array([np.nanstd(norm_ap)]), 1e-6, None)

    z_res = normative.compute_z_scores(
        clinical_gradients = covid_ap.reshape(-1, 1),
        reference_mean     = ref_mean,
        reference_std      = ref_std,
        z_threshold        = 1.96,
    )
    align_z_scores[hemi] = z_res.z_scores.squeeze()   # (23,)
    print(f"  ✓ [{hemi}] AP alignment Z: "
          f"mean={align_z_scores[hemi].mean():.3f}  SD={align_z_scores[hemi].std():.3f}")

# Cohen's d_z
ap_effect = {hemi: _cohens_dz_bootstrap(align_z_scores[hemi])
             for hemi in CFG["hemispheres"]}
print(f"  ✓ Cohen's d_z LH = {ap_effect['L']['d']:.3f} "
      f"[{ap_effect['L']['d_lower']:.3f}, {ap_effect['L']['d_upper']:.3f}]")

# Disparidade de Procrustes por sujeito
procrustes_disparity = {}
for hemi in CFG["hemispheres"]:
    tmpl = norm_hipp_template[hemi]
    procrustes_disparity[hemi] = np.array([
        _procrustes_disparity(covid_hipp_grads[sid][hemi].gradients, tmpl)
        for sid in COVID_SUBJECT_IDS
    ])
    print(f"  ✓ [{hemi}] Procrustes disparity: "
          f"mean={np.nanmean(procrustes_disparity[hemi]):.4f}")

# =============================================================================
# 4. GRADIENTES CORTICAIS WHOLE-BRAIN
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 4 — Gradientes Corticais Whole-Brain")
print("="*70)

norm_grad_fc = gradients.compute_gradients(
    connectivity = norm_fc_mean_cd,
    parcellation = parc,
    n_components = CFG["n_components"],
    kernel       = CFG["kernel"],
    approach     = CFG["approach"],
    sparsity     = CFG["sparsity"],
    alpha        = CFG["alpha"],
    align_to_hcp = True,
    random_state = CFG["random_seed"],
)

covid_grad_fc_group, covid_grad_fc_indiv = gradients.compute_group_gradients(
    connectivity_list = covid_fc_batch,
    parcellation      = parc,
    n_components      = CFG["n_components"],
    kernel            = CFG["kernel"],
    approach          = CFG["approach"],
    sparsity          = CFG["sparsity"],
    alpha             = CFG["alpha"],
    align_to_hcp      = True,
    random_state      = CFG["random_seed"],
)

_, norm_grad_fc_indiv = gradients.compute_group_gradients(
    connectivity_list = norm_fc_batch,
    parcellation      = parc,
    n_components      = CFG["n_components"],
    kernel            = CFG["kernel"],
    approach          = CFG["approach"],
    sparsity          = CFG["sparsity"],
    align_to_hcp      = True,
    random_state      = CFG["random_seed"],
)

print(f"  ✓ G1 cortical normativo: expl. var. = {norm_grad_fc.variance_explained[0]:.1%}")

# =============================================================================
# 5. JOINT CORTICAL-HIPPOCAMPAL EMBEDDING
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 5 — Joint Cortical-Hippocampal Embedding")
print("="*70)

def _group_hc_cortical_fc(subject_ids: list, hipp_ts_dir: Path,
                            cort_ts_root: Path, hemi: str) -> np.ndarray:
    """FC hipp→cortex média de grupo (V_hipp, 200)."""
    fcs = []
    for sid in subject_ids:
        try:
            ht = _load_hipp_ts(sid, hemi, hipp_ts_dir)
            ct = _load_schaefer_ts(sid, cort_ts_root)
            fcs.append(_compute_hc_cortical_fc(ht, ct))
        except FileNotFoundError:
            continue
    if not fcs:
        raise RuntimeError(f"Nenhuma timeseries hipocampal encontrada em {hipp_ts_dir}")
    return np.stack(fcs).mean(axis=0)

covid_hc_fc = {}
norm_hc_fc  = {}
for hemi in CFG["hemispheres"]:
    print(f"  Calculando FC hipp→cortex grupo [{hemi}] ...")
    covid_hc_fc[hemi] = _group_hc_cortical_fc(
        COVID_SUBJECT_IDS, CFG["hipp_ts_covid_dir"], CFG["covid_schaefer_ts_dir"], hemi)
    norm_hc_fc[hemi]  = _group_hc_cortical_fc(
        NORM_SUBJECT_IDS,  CFG["hipp_ts_norm_dir"],  CFG["norm_schaefer_ts_dir"],  hemi)
    print(f"  ✓ [{hemi}] FC shape: {covid_hc_fc[hemi].shape}")

joint_results = {}
for hemi in CFG["hemispheres"]:
    joint_results[hemi] = {}
    for grp, hc_fc, cort_grad in [
        ("norm",  norm_hc_fc[hemi],  norm_grad_fc),
        ("covid", covid_hc_fc[hemi], covid_grad_fc_group),
    ]:
        surf_ex = list((covid_surfaces if grp == "covid" else norm_surfaces).values())[0][hemi]
        joint_results[hemi][grp] = joint_cortical_hippocampal_gradients(
            cortical_gradients   = cort_grad,
            hc_cortical_fc       = hc_fc,
            surface              = surf_ex,
            method               = "sequential",
            n_components         = CFG["n_components"],
            kernel               = CFG["hipp_kernel"],
            sparsity             = CFG["hipp_sparsity"],
            alpha                = CFG["alpha"],
            random_state         = CFG["random_seed"],
            hippomaps_reference  = norm_hipp_template[hemi],
        )
        pos = joint_results[hemi][grp].cortical_hipp_position
        print(f"  ✓ [{hemi}] {grp}: posição hipp G-space = "
              f"[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")

    hipp_shift = (joint_results[hemi]["covid"].cortical_hipp_position -
                  joint_results[hemi]["norm"].cortical_hipp_position)
    print(f"  ✓ [{hemi}] Deslocamento G1: {hipp_shift[0]:+.4f}")
    np.save(CFG["output_dir"] / "joint" / f"hipp_shift_{hemi}.npy", hipp_shift)

for hemi in CFG["hemispheres"]:
    for grp, obj in joint_results[hemi].items():
        with open(CFG["output_dir"] / "joint" / f"joint_{grp}_{hemi}.pkl", "wb") as f:
            pickle.dump(obj, f)

# =============================================================================
# 6. PERFIS DE SUBFIELD + Z-SCORES
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 6 — Perfis de Subfield e Z-scores Normativos")
print("="*70)

N_SF = len(CFG["subfields"])
K    = CFG["n_hipp_components"]

def _profiles_to_tensor(grads_dict: dict, sids: list, hemi: str,
                         surfaces_dict: dict) -> np.ndarray:
    """(N, N_SF, K) tensor de G-médios por subfield."""
    T = np.full((len(sids), N_SF, K), np.nan)
    for i, sid in enumerate(sids):
        df = hippocampal_subfield_profile(
            result  = grads_dict[sid][hemi],
            surface = surfaces_dict[sid][hemi],
        )
        for j, sf in enumerate(CFG["subfields"]):
            row = df[df["subfield"] == sf]
            if len(row):
                for k in range(K):
                    col = f"G{k+1}_mean"
                    if col in row.columns:
                        T[i, j, k] = row[col].values[0]
    return T

for hemi in CFG["hemispheres"]:
    covid_sf = _profiles_to_tensor(covid_hipp_grads, COVID_SUBJECT_IDS, hemi, covid_surfaces)
    norm_sf  = _profiles_to_tensor(norm_hipp_grads,  NORM_SUBJECT_IDS,  hemi, norm_surfaces)

    ref_mean = np.nanmean(norm_sf.reshape(CFG["n_norm"], -1), axis=0)
    ref_std  = np.clip(np.nanstd(norm_sf.reshape(CFG["n_norm"], -1), axis=0), 1e-6, None)

    sf_z_res = normative.compute_z_scores(
        clinical_gradients = covid_sf.reshape(CFG["n_covid"], -1),
        reference_mean     = ref_mean,
        reference_std      = ref_std,
        z_threshold        = 1.96,
    )
    np.save(CFG["output_dir"] / "normative" / f"subfield_z_{hemi}.npy",
            sf_z_res.z_scores.reshape(CFG["n_covid"], N_SF, K))
    print(f"  ✓ [{hemi}] Subfield Z-scores: mean |Z| = "
          f"{np.abs(sf_z_res.z_scores).mean():.3f}")

# =============================================================================
# 7. GRADIENTES CORTICAIS WHOLE-BRAIN — MODELOS NULOS
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 7 — Modelos Nulos")
print("="*70)

mean_g1_cortex = norm_grad_fc.gradients[:, 0]   # (200,)
ap_proj = norm_hc_fc["L"] @ hippomaps_maps["L"]["fc_gradient_ap"]
norm_ap_proj = ap_proj / (np.linalg.norm(norm_hc_fc["L"], axis=0) + 1e-12)

moran_hipp = null_models.moran_spectral_randomisation(
    brain_map    = mean_g1_cortex,
    parcellation = parc,
    n_perm       = CFG["n_moran"],
    random_state = CFG["random_seed"],
)

spin_g1_ap = null_models.spin_test(
    brain_map    = mean_g1_cortex,
    target_map   = norm_ap_proj,
    parcellation = parc,
    n_perm       = CFG["n_spin"],
    method       = "spearman",
    random_state = CFG["random_seed"],
)
print(f"  ✓ Spin G1 vs AP_proj: r={spin_g1_ap['r_obs']:.3f}  "
      f"p_spin={spin_g1_ap['p_value']:.4f}")

with open(CFG["output_dir"] / "surrogates" / "spin_g1_ap.pkl", "wb") as f:
    pickle.dump(spin_g1_ap, f)

# =============================================================================
# 8. MACHINE LEARNING
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 8 — Machine Learning (Features Hipocampais)")
print("="*70)

feature_blocks  = []
feature_names_l = []

for hemi in CFG["hemispheres"]:
    feature_blocks.append(align_z_scores[hemi].reshape(-1, 1))
    feature_names_l.append([f"ap_align_z_{hemi}"])
    feature_blocks.append(procrustes_disparity[hemi].reshape(-1, 1))
    feature_names_l.append([f"procrustes_disp_{hemi}"])
    sf_z_path = CFG["output_dir"] / "normative" / f"subfield_z_{hemi}.npy"
    if sf_z_path.exists():
        sf_z = np.load(str(sf_z_path))   # (23, N_SF, K)
        feature_blocks.append(sf_z[:, :, 0])   # G1 por subfield
        feature_names_l.append([f"sf_{sf}_G1_z_{hemi}" for sf in CFG["subfields"]])

X_hipp = np.hstack(feature_blocks)   # (23, n_feat)
fn     = [n for block in feature_names_l for n in block]

# Remover variância zero e imputar NaN
var_mask = np.nanstd(X_hipp, axis=0) > 1e-6
X_hipp   = X_hipp[:, var_mask]
fn       = [f for f, m in zip(fn, var_mask) if m]
from sklearn.impute import SimpleImputer
X_hipp = SimpleImputer(strategy="median").fit_transform(X_hipp)
print(f"  ✓ Feature matrix: {X_hipp.shape}")

from baybraingrads.ml import GradientFeatureMatrix
feat_obj = GradientFeatureMatrix(X=X_hipp, feature_names=fn,
                                  subject_ids=COVID_SUBJECT_IDS,
                                  metadata={"source": "pipeline2_hippocampal"})

ml_results = {}
for tname, y in [("sofa", y_sofa), ("apache2", y_apache), ("ventdays", y_ventdays)]:
    print(f"  Nested CV → {tname} ...")
    ml_results[tname] = ml.nested_cv_regressor(
        X=X_hipp, y=y, outer_folds=CFG["cv_outer"], inner_folds=CFG["cv_inner"],
        n_repeats=CFG["cv_repeats"], random_state=CFG["random_seed"])
    ml_results[f"{tname}_perm"] = ml.permutation_test(
        X=X_hipp, y=y, n_permutations=CFG["n_perm_ml"],
        task="regression", random_state=CFG["random_seed"])
    print(f"    R²={ml_results[tname].mean_score:.3f}  "
          f"p_perm={ml_results[tname+'_perm'].p_value:.4f}")

shap_hipp = ml.shap_feature_importance(X=X_hipp, y=y_sofa,
                                        feature_names=fn,
                                        random_state=CFG["random_seed"])
umap_hipp = ml.umap_embedding(feature_matrix=feat_obj, n_components=2,
                               n_neighbors=10, min_dist=0.3,
                               random_state=CFG["random_seed"])

for name, obj in [("shap_hipp", shap_hipp), ("umap_hipp", umap_hipp)]:
    with open(CFG["output_dir"] / "ml" / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)

# =============================================================================
# 9. INFERÊNCIA BAYESIANA
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 9 — Inferência Bayesiana")
print("="*70)

bayes_ap_lh = bayesian.fit_normative_deviation_model(
    clinical_gradients = align_z_scores["L"].reshape(-1, 1),
    hcp_reference_mean = np.array([0.0]),
    hcp_reference_std  = np.array([1.0]),
    component          = 0,
    draws=CFG["draws"], tune=CFG["tune"], chains=CFG["chains"],
    target_accept=CFG["target_accept"], random_seed=CFG["random_seed"],
)
print(f"  ✓ AP LH: convergido={bayes_ap_lh.converged}  "
      f"divergências={bayes_ap_lh.divergences}")

bayes_ap_rh = bayesian.fit_normative_deviation_model(
    clinical_gradients = align_z_scores["R"].reshape(-1, 1),
    hcp_reference_mean = np.array([0.0]),
    hcp_reference_std  = np.array([1.0]),
    component          = 0,
    draws=CFG["draws"], tune=CFG["tune"], chains=CFG["chains"],
    target_accept=CFG["target_accept"], random_seed=CFG["random_seed"],
)

norm_hipp_g1_lh = np.array([
    norm_hipp_grads[sid]["L"].gradients[:, 0].mean() for sid in NORM_SUBJECT_IDS])
covid_hipp_g1_lh = np.array([
    covid_hipp_grads[sid]["L"].gradients[:, 0].mean() for sid in COVID_SUBJECT_IDS])

bayes_hipp_g1 = bayesian.fit_normative_deviation_model(
    clinical_gradients = covid_hipp_g1_lh.reshape(-1, 1),
    hcp_reference_mean = np.array([norm_hipp_g1_lh.mean()]),
    hcp_reference_std  = np.clip(np.array([norm_hipp_g1_lh.std()]), 1e-6, None),
    component          = 0,
    draws=CFG["draws"], tune=CFG["tune"], chains=CFG["chains"],
    target_accept=CFG["target_accept"], random_seed=CFG["random_seed"],
)

bayes_ap_sofa = bayesian.fit_clinical_regression_model(
    gradient_scores = align_z_scores["L"],
    predictor       = y_sofa,
    predictor_name  = "sofa",
    standardise     = True,
    draws=CFG["draws"], tune=CFG["tune"], chains=CFG["chains"],
    target_accept=CFG["target_accept"], random_seed=CFG["random_seed"],
)
bayes_ap_apache = bayesian.fit_clinical_regression_model(
    gradient_scores = align_z_scores["L"],
    predictor       = y_apache,
    predictor_name  = "apache2",
    standardise     = True,
    draws=CFG["draws"], tune=CFG["tune"], chains=CFG["chains"],
    target_accept=CFG["target_accept"], random_seed=CFG["random_seed"],
)

model_comparison = bayesian.compare_models([bayes_ap_lh, bayes_ap_rh, bayes_hipp_g1])

for name, obj in [("bayes_ap_lh", bayes_ap_lh), ("bayes_ap_rh", bayes_ap_rh),
                  ("bayes_hipp_g1", bayes_hipp_g1),
                  ("bayes_ap_sofa", bayes_ap_sofa), ("bayes_ap_apache", bayes_ap_apache)]:
    with open(CFG["output_dir"] / "bayesian" / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)

# =============================================================================
# 10. FIGURAS
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 10 — Gerando Figuras")
print("="*70)

V = viz.Visualizer(output_dir=CFG["figures_dir"], dpi=300)

covid_hipp_mean_L = np.stack([
    covid_hipp_grads[sid]["L"].gradients for sid in COVID_SUBJECT_IDS]).mean(0)

V.plot_hippocampal_surface(
    surface         = list(covid_surfaces.values())[0]["L"],
    gradient_scores = covid_hipp_mean_L[:, 0],
    title           = "Figure 1 — Hippocampal G1 (COVID-ICU mean, LH)",
    filename        = "fig1_hipp_gradient_surface.pdf",
)
V.plot_joint_gradient_scatter(
    cortical_gradients  = norm_grad_fc.gradients,
    hipp_position_norm  = joint_results["L"]["norm"].cortical_hipp_position,
    hipp_position_covid = joint_results["L"]["covid"].cortical_hipp_position,
    parcellation        = parc,
    filename            = "fig2_joint_embedding.pdf",
)
V.plot_alignment_scores(
    align_z_lh   = align_z_scores["L"],
    align_z_rh   = align_z_scores["R"],
    bayes_ap_lh  = bayes_ap_lh,
    bayes_ap_rh  = bayes_ap_rh,
    effect_sizes = ap_effect,
    clinical_df  = clinical_df,
    filename     = "fig3_alignment_scores.pdf",
)
for hemi in CFG["hemispheres"]:
    sf_z = np.load(str(CFG["output_dir"] / "normative" / f"subfield_z_{hemi}.npy"))
    V.plot_hippocampal_deviation_map(
        surface      = list(covid_surfaces.values())[0][hemi],
        deviation_sf = np.abs(sf_z[:, :, 0]).mean(axis=0),
        subfields    = CFG["subfields"],
        hemisphere   = hemi,
        filename     = f"fig4_subfield_deviation_{hemi}.pdf",
    )
V.plot_hippomaps_comparison(
    grad_scores    = covid_hipp_mean_L[:, 0],
    hippomaps_ap   = hippomaps_maps["L"]["fc_gradient_ap"],
    hippomaps_pd   = hippomaps_maps["L"]["fc_gradient_pd"],
    hippomaps_t1t2 = hippomaps_maps["L"]["t1t2_myelin"],
    spin_result    = spin_g1_ap,
    filename       = "fig5_hippomaps_comparison.pdf",
)
V.plot_procrustes_panel(
    disparity_L  = procrustes_disparity["L"],
    disparity_R  = procrustes_disparity["R"],
    clinical_df  = clinical_df,
    filename     = "fig6_procrustes.pdf",
)
V.plot_bayesian_diagnostics(result=bayes_ap_lh, filename="fig7_bayes_ap_lh.pdf")
V.plot_umap_clinical(umap_result=umap_hipp, clinical_df=clinical_df,
                     filename="fig8_umap_hipp.pdf")
V.plot_shap_summary(shap_result=shap_hipp, parcellation=None, top_n=15,
                    filename="fig9_shap_hipp.pdf")

# =============================================================================
# 11. TABELAS DE RESULTADOS
# =============================================================================

print("\n" + "="*70)
print("  ETAPA 11 — Salvando Tabelas")
print("="*70)

# Tabela 1: Alinhamento AP/PD por sujeito
pd.DataFrame({
    "subject_id"    : COVID_SUBJECT_IDS,
    "ap_align_L"    : [covid_hipp_grads[s]["L"].ap_gradient_correlation or np.nan
                       for s in COVID_SUBJECT_IDS],
    "ap_align_R"    : [covid_hipp_grads[s]["R"].ap_gradient_correlation or np.nan
                       for s in COVID_SUBJECT_IDS],
    "ap_align_z_L"  : align_z_scores["L"],
    "ap_align_z_R"  : align_z_scores["R"],
    "procrustes_L"  : procrustes_disparity["L"],
    "procrustes_R"  : procrustes_disparity["R"],
    "sofa"          : y_sofa,
    "apache2"       : y_apache,
    "mech_vent_days": y_ventdays,
}).to_csv(CFG["tables_dir"] / "table1_alignment_summary.csv", index=False)

# Tabela 2: Bayesian AP LH summary
bayes_ap_lh.summary.to_csv(CFG["tables_dir"] / "table2_bayesian_ap_summary.csv", index=False)

# Tabela 3: ML performance
pd.DataFrame([{
    "target" : k,
    "mean_r2": ml_results[k].mean_score,
    "sd_r2"  : ml_results[k].std_score,
    "p_perm" : ml_results[f"{k}_perm"].p_value,
} for k in ["sofa", "apache2", "ventdays"]]).to_csv(
    CFG["tables_dir"] / "table3_ml_performance.csv", index=False)

# Tabela 4: Null models
pd.DataFrame([{
    "test"   : "G1 cortical vs AP_proj (spin)",
    "r_obs"  : spin_g1_ap["r_obs"],
    "p_spin" : spin_g1_ap["p_value"],
    "n_perm" : spin_g1_ap["n_perm"],
}]).to_csv(CFG["tables_dir"] / "table4_null_models.csv", index=False)

print("\n" + "="*70)
print("  PIPELINE 2 COMPLETO")
print(f"  Resultados: {CFG['output_dir']}")
print(f"  Figuras:    {CFG['figures_dir']}")
print(f"  Tabelas:    {CFG['tables_dir']}")
print("="*70)
