#!/usr/bin/env python3
"""
=============================================================================
GERAÇÃO DE TIMESERIES HIPOCAMPAIS (hipp_ts)
A partir do BOLD já denoisado + superfícies HippUnfold (via Singularity)

DATASETS:
  [1] sarscov2   N=23  (sub-01…sub-24, excl. sub-21)
  [2] ds000221   N=36  (sub-010003…sub-010317)

SITUAÇÃO INICIAL:
  ✓ BOLD já denoisado (espaço T1w nativo, aCompCor):
       data/output/rsfmri/v4/denoising/acompcor/{sub}/{sub}_desc-denoised_bold.nii.gz
  ✓ Schaefer-200 timeseries (já denoisadas e extraídas):
       sarscov2 → data/proc/ts_schaefer200/sarscov2/v4/{sub}/timeseries.npy
       ds000221 → data/proc/matrices/ds000221/fc/schaefer200/{sub}/timeseries.npy
  ✓ Container Singularity HippUnfold:
       info/containers/hippunfold.sif

NOTA SOBRE O BOLD:
  O fMRIPrep deste projeto gerou BOLD apenas em espaço MNI152. Não existe
  space-T1w direto do fMRIPrep. Usamos portanto o BOLD já denoisado pelo
  pipeline aCompCor (espaço T1w nativo), que é exatamente o mesmo sinal
  do qual as timeseries Schaefer-200 foram extraídas.
  Como o BOLD já está denoisado, NÃO aplicamos denoising de novo.
  Apenas descartamos os N_SCANS_SKIP primeiros volumes para garantir
  que T' seja idêntico ao das timeseries Schaefer-200.

SAÍDAS:
  data/proc/hipp_ts/sarscov2/v1/{sub}/{sub}_hemi-L_hipp_ts.npy  → (T', V)
  data/proc/hipp_ts/sarscov2/v1/{sub}/{sub}_hemi-R_hipp_ts.npy
  data/proc/hipp_ts/ds000221/ds_v1/{sub}/{sub}_hemi-L_hipp_ts.npy
  data/proc/hipp_ts/ds000221/ds_v1/{sub}/{sub}_hemi-R_hipp_ts.npy

USO:
  python generate_hipp_timeseries.py                     # ambos os datasets
  python generate_hipp_timeseries.py --dataset sarscov2  # só sarscov2
  python generate_hipp_timeseries.py --dataset ds000221  # só ds000221
  python generate_hipp_timeseries.py sub-01              # sujeito específico
  python generate_hipp_timeseries.py --overwrite         # força reprocessamento

DEPENDÊNCIAS: pip install nibabel numpy scipy
=============================================================================
"""

import sys
import subprocess
import warnings
import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import map_coordinates

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

ROOT = Path("/mnt/nvme1n1p1/sars_cov_2_project")

# ── Caminhos sarscov2 ─────────────────────────────────────────────────────────
BIDS_SARS        = ROOT / "data" / "input"  / "bids"
DENOISED_SARS    = ROOT / "data" / "output" / "rsfmri" / "v4" / "denoising" / "acompcor"
HIPPUNFOLD_SARS  = ROOT / "data" / "output" / "unfold"  / "sarscov2" / "v1"
HIPP_TS_SARS     = ROOT / "data" / "proc"   / "hipp_ts" / "sarscov2" / "v1"
SCHAEFER_TS_SARS = ROOT / "data" / "proc"   / "ts_schaefer200" / "sarscov2" / "v4"

SUBJECTS_SARS = [f"sub-{i:02d}" for i in range(1, 25) if i != 21]   # 23 sujeitos

# ── Caminhos ds000221 ─────────────────────────────────────────────────────────
# NOTA: se o pipeline de denoising do ds000221 ainda não foi rodado,
#       DENOISED_DS pode não existir — o script reportará com clareza.
BIDS_DS          = ROOT / "data" / "input"  / "bids_ds"
DENOISED_DS      = ROOT / "data" / "output" / "rsfmri" / "ds_v1" / "denoising" / "acompcor"
HIPPUNFOLD_DS    = ROOT / "data" / "output" / "unfold"  / "ds000221" / "v1"
HIPP_TS_DS       = ROOT / "data" / "proc"   / "hipp_ts" / "ds000221" / "ds_v1"
# Schaefer ts ds000221 vive junto com as matrizes FC (timeseries.npy por subdir)
SCHAEFER_TS_DS   = ROOT / "data" / "proc"   / "matrices" / "ds000221" / "fc" / "schaefer200"

SUBJECTS_DS = [
    "sub-010003", "sub-010006", "sub-010016", "sub-010028", "sub-010032",
    "sub-010034", "sub-010039", "sub-010043", "sub-010047", "sub-010049",
    "sub-010059", "sub-010067", "sub-010091", "sub-010092", "sub-010165",
    "sub-010183", "sub-010200", "sub-010227", "sub-010231", "sub-010243",
    "sub-010244", "sub-010246", "sub-010254", "sub-010271", "sub-010276",
    "sub-010278", "sub-010282", "sub-010283", "sub-010288", "sub-010296",
    "sub-010302", "sub-010303", "sub-010304", "sub-010306", "sub-010310",
    "sub-010317",
]   # 36 sujeitos

# ── Singularity ───────────────────────────────────────────────────────────────
SIF_PATH = ROOT / "info" / "containers" / "hippunfold.sif"

# ── Parâmetros comuns ─────────────────────────────────────────────────────────
HEMISPHERES  = ["L", "R"]
RESOLUTION   = "0p5mm"
SURFACE_TYPE = "midthickness"
TR           = 1.5   # segundos
N_SCANS_SKIP = 5     # DEVE ser igual ao pipeline Schaefer-200

# =============================================================================
# MAPEAMENTO DATASET → CONFIGURAÇÃO
# =============================================================================

DATASET_CFG = {
    "sarscov2": {
        "subjects"    : SUBJECTS_SARS,
        "bids_dir"    : BIDS_SARS,
        "denoised_dir": DENOISED_SARS,
        "hippunfold"  : HIPPUNFOLD_SARS,
        "hipp_ts"     : HIPP_TS_SARS,
        "schaefer_ts" : SCHAEFER_TS_SARS,
        # fn(sid) → Path para timeseries Schaefer-200
        "sch_ts_fn"   : lambda s, r: r / s / "timeseries.npy",
    },
    "ds000221": {
        "subjects"    : SUBJECTS_DS,
        "bids_dir"    : BIDS_DS,
        "denoised_dir": DENOISED_DS,
        "hippunfold"  : HIPPUNFOLD_DS,
        "hipp_ts"     : HIPP_TS_DS,
        "schaefer_ts" : SCHAEFER_TS_DS,
        # timeseries.npy está dentro do subdir de cada sujeito na pasta de matrizes
        "sch_ts_fn"   : lambda s, r: r / s / "timeseries.npy",
    },
}

# =============================================================================
# PARTE A — RODAR HIPPUNFOLD VIA SINGULARITY
# =============================================================================

def _outputs_exist(subject_id: str, hippunfold_dir: Path) -> bool:
    """Retorna True se os 4 arquivos de saída HippUnfold existem."""
    d = hippunfold_dir / subject_id / "surf"
    for hemi in HEMISPHERES:
        h = f"hemi-{hemi}"
        surf  = d / f"{subject_id}_{h}_space-T1w_den-{RESOLUTION}_label-hipp_{SURFACE_TYPE}.surf.gii"
        label = d / f"{subject_id}_{h}_space-T1w_den-{RESOLUTION}_label-hipp_subfields.label.gii"
        if not surf.exists() or not label.exists():
            return False
    return True


def run_hippunfold(subject_id: str, bids_dir: Path,
                   hippunfold_dir: Path, n_cores: int = 32) -> bool:
    """
    Executa HippUnfold para um sujeito via Singularity (BIDS-App).

    Monta bids_dir em /bids (read-only) e hippunfold_dir em /output.
    --cleanenv isola o ambiente do container do host.
    """
    if not SIF_PATH.exists():
        raise FileNotFoundError(f"Container não encontrado:\n  {SIF_PATH}")

    hippunfold_dir.mkdir(parents=True, exist_ok=True)
    label = subject_id.replace("sub-", "")

    cmd = [
        "singularity", "run", "--cleanenv",
        "--bind", f"{bids_dir}:/bids:ro",
        "--bind", f"{hippunfold_dir}:/output",
        str(SIF_PATH),
        "/bids", "/output", "participant",
        "--participant_label", label,
        "--modality",         "T1w",
        "--output_density",   RESOLUTION,
        "--cores",            str(n_cores),
    ]

    print(f"\n  ▶ {subject_id}  —  HippUnfold via Singularity")
    print(f"    {' '.join(cmd)}\n")

    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, check=False)
    except FileNotFoundError:
        print("  ✗ 'singularity' não encontrado no PATH.")
        print("    Tente:  module load singularity")
        return False

    log_path = hippunfold_dir / f"{subject_id}_hippunfold.log"
    log_path.write_text(result.stdout)
    for ln in result.stdout.strip().splitlines()[-20:]:
        print(f"    {ln}")
    print(f"    Log completo: {log_path}\n")

    if result.returncode != 0:
        print(f"  ✗ returncode={result.returncode}")
        return False
    if _outputs_exist(subject_id, hippunfold_dir):
        print(f"  ✓ HippUnfold OK: {subject_id}")
        return True
    print("  ✗ HippUnfold terminou mas arquivos não encontrados.")
    return False

# =============================================================================
# PARTE B — AMOSTRAR BOLD DENOISADO NOS VÉRTICES HIPPUNFOLD
# =============================================================================

def _load_vertices(subject_id: str, hemisphere: str,
                   hippunfold_dir: Path) -> np.ndarray:
    """Carrega coordenadas dos vértices HippUnfold em mm (espaço T1w)."""
    h    = f"hemi-{hemisphere}"
    path = (hippunfold_dir / subject_id / "surf" /
            f"{subject_id}_{h}_space-T1w_den-{RESOLUTION}_label-hipp_{SURFACE_TYPE}.surf.gii")
    if not path.exists():
        raise FileNotFoundError(f"Superfície não encontrada:\n  {path}")
    return nib.load(str(path)).darrays[0].data.astype(np.float32)   # (V, 3)


def _find_denoised_bold(subject_id: str, denoised_dir: Path) -> Path:
    """
    Localiza o BOLD já denoisado (espaço T1w nativo).

    Layout esperado:
      {denoised_dir}/{subject_id}/{subject_id}_desc-denoised_bold.nii.gz
    """
    p = denoised_dir / subject_id / f"{subject_id}_desc-denoised_bold.nii.gz"
    if p.exists():
        return p
    # Fallback: flat layout (sem subdir por sujeito)
    p2 = denoised_dir / f"{subject_id}_desc-denoised_bold.nii.gz"
    if p2.exists():
        return p2
    available = ([f.name for f in (denoised_dir / subject_id).glob("*.nii.gz")]
                 if (denoised_dir / subject_id).exists() else [])
    raise FileNotFoundError(
        f"BOLD denoisado não encontrado para {subject_id}.\n"
        f"  Esperado em: {p}\n"
        f"  Disponíveis: {available}\n"
        f"  NOTA: para ds000221, certifique-se de que o pipeline aCompCor "
        f"foi rodado e ajuste DENOISED_DS se necessário."
    )


def sample_bold_at_vertices(bold_path: Path,
                             vertices_mm: np.ndarray) -> np.ndarray:
    """
    Interpola o BOLD 4D denoisado nos vértices HippUnfold via trilinear.

    BOLD e superfície estão ambos em espaço T1w — conversão direta
    mm → voxel via affine inverso do NIfTI.

    Retorna (T, V) float32.  Vértices fora do FOV recebem 0.0.
    """
    img    = nib.load(str(bold_path))
    data   = img.get_fdata(dtype=np.float32)   # (X, Y, Z, T)
    affine = img.affine
    T, V   = data.shape[3], vertices_mm.shape[0]

    # mm → índices voxel float
    aff_inv = np.linalg.inv(affine)
    hom     = np.hstack([vertices_mm, np.ones((V, 1), dtype=np.float32)])
    vox     = (aff_inv @ hom.T)[:3].T   # (V, 3)

    xyz_max   = np.array(data.shape[:3], dtype=float) - 1.0
    in_bounds = np.all((vox >= 0) & (vox <= xyz_max), axis=1)
    pct       = 100 * in_bounds.mean()
    print(f"        Vértices dentro do FOV: {in_bounds.sum()}/{V} ({pct:.1f}%)")
    if pct < 80:
        warnings.warn(
            f"Apenas {pct:.1f}% dos vértices dentro do volume BOLD. "
            "Verifique se BOLD e superfície estão em space-T1w.",
            RuntimeWarning, stacklevel=2,
        )

    coords = vox[in_bounds].T   # (3, V_valid)
    ts     = np.zeros((T, V), dtype=np.float32)
    for t in range(T):
        if t % 50 == 0:
            print(f"        Volume {t:4d}/{T} ...", end="\r", flush=True)
        ts[t, in_bounds] = map_coordinates(
            data[:, :, :, t], coords, order=1, mode="nearest", prefilter=False)
    print(f"        ✓ {T} volumes × {V} vértices               ")
    return ts   # (T, V) — AINDA com os N_SCANS_SKIP primeiros volumes


def trim_timeseries(ts_raw: np.ndarray) -> np.ndarray:
    """
    Descarta os N_SCANS_SKIP primeiros volumes.

    O BOLD já está denoisado — não há regressão de confounds a fazer.
    Apenas alinhar T' com as timeseries Schaefer-200.
    """
    return ts_raw[N_SCANS_SKIP:, :]   # (T', V)

# =============================================================================
# VERIFICAÇÃO DE CONSISTÊNCIA
# =============================================================================

def _load_schaefer_ts(subject_id: str, schaefer_ts_root: Path,
                      sch_ts_fn) -> np.ndarray:
    """Carrega timeseries Schaefer-200 do sujeito. Levanta FileNotFoundError se ausente."""
    p = sch_ts_fn(subject_id, schaefer_ts_root)
    if p.exists():
        return np.load(str(p), mmap_mode="r")
    raise FileNotFoundError(
        f"Schaefer-200 ts não encontrado para {subject_id}.\n"
        f"  Esperado em: {p}"
    )


def verify_consistency(subject_id: str, cfg: dict) -> bool:
    """
    Confirma que T' das hipp_ts == T' das Schaefer-200 ts.
    Essencial para que FC hipocampal→cortical seja calculável.
    """
    try:
        sch = _load_schaefer_ts(subject_id, cfg["schaefer_ts"], cfg["sch_ts_fn"])
        T_sch = sch.shape[0]
    except FileNotFoundError as e:
        print(f"  ✗ {e}")
        return False

    ok = True
    for hemi in HEMISPHERES:
        p = cfg["hipp_ts"] / subject_id / f"{subject_id}_hemi-{hemi}_hipp_ts.npy"
        if not p.exists():
            print(f"  ✗ [{hemi}] hipp_ts não encontrado: {p.name}")
            ok = False
            continue
        arr = np.load(str(p), mmap_mode="r")
        T_h, V_h = arr.shape
        if T_h == T_sch:
            print(f"  ✓ [{hemi}] T'={T_h}  V={V_h}  (consistente com Schaefer T'={T_sch})")
        else:
            print(f"  ✗ [{hemi}] MISMATCH: hipp_ts T'={T_h}  Schaefer T'={T_sch}")
            print(f"     Verificar N_SCANS_SKIP={N_SCANS_SKIP}")
            ok = False
    return ok

# =============================================================================
# PIPELINE POR SUJEITO
# =============================================================================

def process_subject(subject_id: str, cfg: dict, overwrite: bool = False) -> bool:
    """Amostragem + trim para um sujeito de um dataset. Retorna True se OK."""
    print(f"\n{'─'*60}")
    print(f"  {subject_id}")
    print(f"{'─'*60}")

    hipp_ts_dir = cfg["hipp_ts"]
    out = {h: hipp_ts_dir / subject_id / f"{subject_id}_hemi-{h}_hipp_ts.npy"
           for h in HEMISPHERES}

    if not overwrite and all(p.exists() for p in out.values()):
        print("  ✓ Já processado. Use --overwrite para reprocessar.")
        return True

    if not _outputs_exist(subject_id, cfg["hippunfold"]):
        print(f"  ✗ HippUnfold ausente. Rode a Etapa 1 para este sujeito.")
        return False

    try:
        bold_path = _find_denoised_bold(subject_id, cfg["denoised_dir"])
    except FileNotFoundError as e:
        print(f"  ✗ {e}")
        return False

    T_bold = nib.load(str(bold_path)).shape[3]
    print(f"  ✓ BOLD: {bold_path.name}  ({T_bold} vol, TR={TR}s, {T_bold*TR/60:.1f} min)")

    for hemi in HEMISPHERES:
        print(f"\n  Hemisfério {hemi}:")
        try:
            vertices = _load_vertices(subject_id, hemi, cfg["hippunfold"])
            print(f"      Superfície: {vertices.shape[0]} vértices")

            print(f"      Amostrando BOLD ...")
            ts_raw   = sample_bold_at_vertices(bold_path, vertices)   # (T, V)

            print(f"      Descartando primeiros {N_SCANS_SKIP} volumes ...")
            ts_trim  = trim_timeseries(ts_raw)                         # (T', V)

            out[hemi].parent.mkdir(parents=True, exist_ok=True)
            np.save(str(out[hemi]), ts_trim)
            print(f"      ✓ Salvo: {out[hemi].relative_to(ROOT)}  {ts_trim.shape}")

        except Exception as e:
            print(f"      ✗ Erro [{hemi}]: {e}")
            import traceback; traceback.print_exc()
            return False

    return True

# =============================================================================
# TABELA DE STATUS
# =============================================================================

def print_summary(dataset_name: str, cfg: dict):
    hipp_ts_dir   = cfg["hipp_ts"]
    hippunfold_dir = cfg["hippunfold"]
    subjects      = cfg["subjects"]
    sch_root      = cfg["schaefer_ts"]
    sch_fn        = cfg["sch_ts_fn"]

    print(f"\n{'='*70}")
    print(f"  STATUS — {dataset_name}  (N={len(subjects)})")
    print(f"{'='*70}")
    print(f"  {'Sujeito':<14}  {'HippUnfold':^12}  {'ts_L':^8}  {'ts_R':^8}  {'T_ok':^12}")
    print(f"  {'─'*14}  {'─'*12}  {'─'*8}  {'─'*8}  {'─'*12}")

    for sid in subjects:
        h_ok = "✓" if _outputs_exist(sid, hippunfold_dir) else "✗"
        l_ok = "✓" if (hipp_ts_dir / sid / f"{sid}_hemi-L_hipp_ts.npy").exists() else "✗"
        r_ok = "✓" if (hipp_ts_dir / sid / f"{sid}_hemi-R_hipp_ts.npy").exists() else "✗"

        t_ok = "─"
        lp = hipp_ts_dir / sid / f"{sid}_hemi-L_hipp_ts.npy"
        sp = sch_fn(sid, sch_root)
        if lp.exists() and sp.exists():
            T_h = np.load(str(lp), mmap_mode="r").shape[0]
            T_s = np.load(str(sp), mmap_mode="r").shape[0]
            t_ok = "✓" if T_h == T_s else f"✗({T_h}≠{T_s})"

        print(f"  {sid:<14}  {h_ok:^12}  {l_ok:^8}  {r_ok:^8}  {t_ok:^12}")

    print(f"{'='*70}\n")

# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

if __name__ == "__main__":

    args       = sys.argv[1:]
    overwrite  = "--overwrite" in args
    args       = [a for a in args if not a.startswith("--")]

    # Determinar qual(is) dataset(s) processar
    dataset_arg = None
    for a in args:
        if a in ("sarscov2", "ds000221"):
            dataset_arg = a
            args = [x for x in args if x != a]
            break

    if dataset_arg:
        datasets_to_run = [dataset_arg]
    else:
        datasets_to_run = ["sarscov2", "ds000221"]

    # Se argumentos restantes parecem sujeitos, filtrar lista
    explicit_subjects = [a for a in args if a.startswith("sub-")]

    print("="*70)
    print("  GERAÇÃO DE TIMESERIES HIPOCAMPAIS")
    print(f"  SIF: {SIF_PATH}")
    print(f"  Datasets: {datasets_to_run}")
    print(f"  Overwrite: {overwrite}")
    print("="*70)

    if not SIF_PATH.exists():
        print(f"\n✗ Container não encontrado: {SIF_PATH}")
        sys.exit(1)
    print(f"\n✓ Container: {SIF_PATH.name}\n")

    for ds_name in datasets_to_run:
        cfg = DATASET_CFG[ds_name]
        subjects_to_run = (explicit_subjects if explicit_subjects
                           else cfg["subjects"])

        print(f"\n{'#'*70}")
        print(f"  DATASET: {ds_name}  ({len(subjects_to_run)} sujeitos)")
        print(f"{'#'*70}")

        # ── Etapa 1: HippUnfold ───────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  ETAPA 1 — HippUnfold ({ds_name})")
        print(f"{'='*60}")

        missing = [s for s in subjects_to_run
                   if not _outputs_exist(s, cfg["hippunfold"])]
        if missing:
            print(f"  {len(missing)} sujeito(s) sem HippUnfold: {missing}")
            failed_hipp = []
            for sid in missing:
                ok = run_hippunfold(
                    sid,
                    bids_dir      = cfg["bids_dir"],
                    hippunfold_dir = cfg["hippunfold"],
                    n_cores        = 32,
                )
                if not ok:
                    failed_hipp.append(sid)
            if failed_hipp:
                print(f"\n  ✗ HippUnfold falhou para: {failed_hipp}")
        else:
            print("  ✓ Todos os sujeitos têm HippUnfold.")

        # ── Etapa 2: Amostragem + Trim ────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  ETAPA 2 — Amostragem BOLD + Trim ({ds_name})")
        print(f"{'='*60}")

        failed_ts = []
        for sid in subjects_to_run:
            if not _outputs_exist(sid, cfg["hippunfold"]):
                print(f"\n  ↷ {sid}: HippUnfold ausente, pulando.")
                failed_ts.append(sid)
                continue
            if not process_subject(sid, cfg, overwrite=overwrite):
                failed_ts.append(sid)

        # ── Etapa 3: Consistência com Schaefer-200 ────────────────────────
        print(f"\n{'='*60}")
        print(f"  ETAPA 3 — Consistência com Schaefer-200 ({ds_name})")
        print(f"{'='*60}")

        for sid in subjects_to_run:
            if sid in failed_ts:
                continue
            print(f"\n  {sid}:")
            verify_consistency(sid, cfg)

        # ── Resumo ────────────────────────────────────────────────────────
        print_summary(ds_name, cfg)
        n_ok = len([s for s in subjects_to_run if s not in failed_ts])
        print(f"  {ds_name}: {n_ok}/{len(subjects_to_run)} concluídos")
        if failed_ts:
            print(f"  Falhas: {failed_ts}")
        print(f"  Saída: {cfg['hipp_ts']}\n")
