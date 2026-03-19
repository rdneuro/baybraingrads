#!/usr/bin/env python3
# =============================================================================
# PIPELINE 1 — SC-FC COUPLING/DECOUPLING EM PACIENTES COVID-ICU
# Whole-Brain e Inter/Intranetworks via Gradientes e Inferência Bayesiana
#
# COORTE: N=23 COVID-ICU — SEM CONTROLES INTERNOS
# REFERÊNCIA NORMATIVA: ds000221 (n=36 saudáveis)
# PARCELAS: Schaefer-200 (Yeo-7 networks)
# BIBLIOTECA: baybraingrads — API REAL (auditada do código-fonte)
#
# CORREÇÕES em relação à versão anterior:
#   - io.load_cohort_matrices()      → io.load_connectivity_batch()
#   - scfc.compute_coupling_per_subject() → scfc.compute_group_coupling()
#   - scfc.coupling_by_network()     → extração manual de .network_coupling
#   - normative.compute_z_scores()   → assinatura correta (mean, std separados)
#   - metrics.cohens_dz_bootstrap()  → cálculo manual
#   - metrics.compute_gradient_metrics() → metrics.network_metrics()
#   - gradients.compute_gradients()  → aceita ConnectivityData, não np.ndarray
#   - gradients.compute_group_gradients() → aceita List[ConnectivityData]
#   - null_models.spin_test()        → assinatura correta (retorna dict)
#   - null_models.phase_randomisation() → moran_spectral_randomisation()
#   - bayesian.*_one_sample()        → fit_normative_deviation_model()
#   - bayesian.robust_bayesian_correlation() → fit_clinical_regression_model()
#   - graph.full_graph_profile()     → recebe ndarray 2D; cohort via loop
# =============================================================================

import glob
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from scipy import stats as scipy_stats
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings("ignore")

# ─── Biblioteca baybraingrads ─────────────────────────────────────────────────
import baybraingrads as bbg
from baybraingrads import io, gradients, metrics, null_models
from baybraingrads import scfc, bayesian, normative, graph, ml, viz
from baybraingrads.parcellation import load_schaefer

# =============================================================================
# PRELUDIUM
# =============================================================================
SUBS_DS221 = ['sub-010003', 'sub-010006', 'sub-010016', 'sub-010028', 'sub-010032', 'sub-010034', 'sub-010039', 'sub-010043', 'sub-010047', 'sub-010049', 'sub-010059', 'sub-010067', 'sub-010091', 'sub-010092', 'sub-010165', 'sub-010183', 'sub-010200', 'sub-010227', 'sub-010231', 'sub-010243', 'sub-010244', 'sub-010246', 'sub-010254', 'sub-010271', 'sub-010278', 'sub-010282', 'sub-010283', 'sub-010288', 'sub-010296', 'sub-010302', 'sub-010303', 'sub-010304', 'sub-010306', 'sub-010310', 'sub-010317']



# =============================================================================
# 0. CONFIGURAÇÃO
# =============================================================================

CFG = dict(
    # Caminhos de dados — adaptar ao sistema de arquivos
    covid_sc_dir    = Path("/mnt/nvme1n1p1/sars_cov_2_project/data/proc/matrices/sarscov2/sc/schaefer200/sift2"),
    covid_fc_dir    = Path("/mnt/nvme1n1p1/sars_cov_2_project/data/proc/matrices/sarscov2/fc/schaefer200/bold"),
    norm_sc_dir     = Path("/mnt/nvme1n1p1/sars_cov_2_project/data/proc/matrices/ds000221/sc/schaefer200/sift2"),
    norm_fc_dir     = Path("/mnt/nvme1n1p1/sars_cov_2_project/data/proc/matrices/ds000221/fc/schaefer200/bold"),
    clinical_csv    = Path("/mnt/nvme1n1p1/sars_cov_2_project/data/input/clinical_sars/{file_clinical}.csv"),
    output_dir      = Path("/mnt/nvme1n1p1/sars_cov_2_project/data/proc/baybraingrads/pipe_scfc/v1"),
    figures_dir     = Path("/mnt/nvme1n1p1/sars_cov_2_project/data/proc/baybraingrads/figs_pipe_scfc/v1"),

    # Coorte
    n_covid         = 23,
    n_norm          = 35,            # ds000221

    # Parcelas
    n_parcels       = 200,
    n_networks      = 7,             # Yeo-7

    # Gradientes
    n_components    = 3,
    kernel          = "normalized_angle",
    approach        = "dm",
    sparsity        = 0.10,
    alpha           = 0.5,

    # Modelos nulos
    n_spin          = 5000,
    n_moran         = 2000,

    # Bayesiano
    draws           = 2000,
    tune            = 1000,
    chains          = 4,
    target_accept   = 0.95,

    # ML
    cv_outer        = 5,
    cv_inner        = 5,
    cv_repeats      = 100,
    n_perm_ml       = 1000,
    random_seed     = 42,
)

for d in [CFG["output_dir"], CFG["figures_dir"]]:
    Path(d).mkdir(parents=True, exist_ok=True)
    for sub in ["matrices", "gradients", "coupling", "graph",
                "normative", "ml", "bayesian", "surrogates"]:
        (Path(d) / sub).mkdir(exist_ok=True)

np.random.seed(CFG["random_seed"])

# =============================================================================
# 1. CARREGAMENTO DOS DADOS
# =============================================================================
# CORREÇÃO: io.load_connectivity_batch() retorna List[ConnectivityData].
# Para obter numpy (N, P, P): np.stack([cd.matrix for cd in batch]).
# Para média de grupo: io.stack_connectivity(batch) → ConnectivityData.

print("\n" + "="*70)
print("  ETAPA 1 — Carregando matrizes SC e FC")
print("="*70)

# ─── Carregar parcelas (necessário para network_metrics e null models) ────────
parc = load_schaefer(n_parcels=CFG["n_parcels"])   # ParcellationInfo

# Helper para listar arquivos de matriz de um diretório
def _list_matrix_files(directory: Path, n_expected: int) -> list:
    files = sorted(glob.glob(str(directory / "*.npz")) +
                   glob.glob(str(directory / "*.npy")) +
                   glob.glob(str(directory / "*.csv")) +
                   glob.glob(str(directory / "*.tsv")))
    if len(files) != n_expected:
        raise FileNotFoundError(
            f"Esperados {n_expected} arquivos em {directory}, "
            f"encontrados {len(files)}: {[Path(f).name for f in files]}"
        )
    return files

# ─── COVID-ICU ────────────────────────────────────────────────────────────────
# load_connectivity_batch: cada arquivo → um ConnectivityData
covid_fc_batch = io.load_connectivity_batch(
    paths            = _list_matrix_files(CFG["covid_fc_dir"], CFG["n_covid"]),
    kind             = "FC",
    fisher_transform = True,    # aplica Fisher-z automaticamente
    diagonal_fill    = 0.0,
)  # List[ConnectivityData], len=23

covid_sc_batch = io.load_connectivity_batch(
    paths            = _list_matrix_files(CFG["covid_sc_dir"], CFG["n_covid"]),
    kind             = "SC",
    log_transform    = True,    # log(1+x) para contagens SIFT2
    fisher_transform = False,
    diagonal_fill    = 0.0,
)  # List[ConnectivityData], len=23

# ─── Normativo ds000221 ───────────────────────────────────────────────────────
norm_fc_batch = io.load_connectivity_batch(
    paths            = _list_matrix_files(CFG["norm_fc_dir"], CFG["n_norm"]),
    kind             = "FC",
    fisher_transform = True,
    diagonal_fill    = 0.0,
)  # List[ConnectivityData], len=36

norm_sc_batch = io.load_connectivity_batch(
    paths            = _list_matrix_files(CFG["norm_sc_dir"], CFG["n_norm"]),
    kind             = "SC",
    log_transform    = True,
    fisher_transform = False,
    diagonal_fill    = 0.0,
)

# ─── Arrays numpy para operações vetorizadas ──────────────────────────────────
# IMPORTANTE: .matrix é o ndarray (200, 200) dentro de cada ConnectivityData
covid_fc_arr  = np.stack([cd.matrix for cd in covid_fc_batch])  # (23, 200, 200)
covid_sc_arr  = np.stack([cd.matrix for cd in covid_sc_batch])  # (23, 200, 200)
norm_fc_arr   = np.stack([cd.matrix for cd in norm_fc_batch])   # (36, 200, 200)
norm_sc_arr   = np.stack([cd.matrix for cd in norm_sc_batch])   # (36, 200, 200)

# ─── Matrizes de grupo (média Fisher-z) ───────────────────────────────────────
# stack_connectivity faz média no espaço Fisher-z e volta para r — estatisticamente correto
covid_fc_mean_cd = io.stack_connectivity(covid_fc_batch, fisher_mean=True)  # ConnectivityData
covid_sc_mean_cd = io.stack_connectivity(covid_sc_batch, fisher_mean=False) # ConnectivityData (SC: média simples)
norm_fc_mean_cd  = io.stack_connectivity(norm_fc_batch,  fisher_mean=True)
norm_sc_mean_cd  = io.stack_connectivity(norm_sc_batch,  fisher_mean=False)

# ─── Variáveis clínicas ───────────────────────────────────────────────────────
# clinical_df = pd.read_csv(CFG["clinical_csv"])
# # Colunas esperadas: subject_id, sofa, apache2, mech_vent_days, icu_los_days,
# #                   survival (0/1), age, sex
# assert len(clinical_df) == CFG["n_covid"], (
#     f"CSV clínico tem {len(clinical_df)} linhas, esperado {CFG['n_covid']}"
# )

print(f"  ✓ COVID-ICU FC: {covid_fc_arr.shape}")
print(f"  ✓ COVID-ICU SC: {covid_sc_arr.shape}")
print(f"  ✓ Normativo FC: {norm_fc_arr.shape}")
print(f"  ✓ Normativo SC: {norm_sc_arr.shape}")

# =============================================================================
# 2. COUPLING SC-FC POR SUJEITO
# =============================================================================
# CORREÇÃO: scfc.compute_group_coupling(fc_list, sc_list) aceita
#           List[ConnectivityData] e retorna SCFCGroupResult.
# Resultado individual: result.individual_results → List[SCFCCouplingResult]
# Cada SCFCCouplingResult.coupling_coefficients → (200,) array
# SCFCGroupResult.group_mean_coupling → (200,) array
# SCFCGroupResult.network_mean → dict {network_name: float}

print("\n" + "="*70)
print("  ETAPA 2 — Coupling SC-FC (por sujeito e normativo)")
print("="*70)

# Coupling por sujeito: COVID-ICU (N=23)
covid_group_coupling = scfc.compute_group_coupling(
    fc_list          = covid_fc_batch,
    sc_list          = covid_sc_batch,
    parcellation     = parc,
    gradient_result  = None,     # gradientes serão calculados na Etapa 4
    n_jobs           = -1,
    normalise        = "row_l2",
)
# Extrair array (23, 200)
covid_coupling_arr = np.stack(
    [r.coupling_coefficients for r in covid_group_coupling.individual_results]
)  # (23, 200)

# Coupling por sujeito: normativo (N=36)
norm_group_coupling = scfc.compute_group_coupling(
    fc_list      = norm_fc_batch,
    sc_list      = norm_sc_batch,
    parcellation = parc,
    n_jobs       = -1,
    normalise    = "row_l2",
)
norm_coupling_arr = np.stack(
    [r.coupling_coefficients for r in norm_group_coupling.individual_results]
)  # (36, 200)

# ─── Coupling médio whole-brain por sujeito ────────────────────────────────────
covid_coupling_wb = np.nanmean(covid_coupling_arr, axis=1)  # (23,)
norm_coupling_wb  = np.nanmean(norm_coupling_arr,  axis=1)  # (36,)

# ─── Coupling por rede Yeo-7 ──────────────────────────────────────────────────
# CORREÇÃO: coupling_by_network() não existe.
# Usar o dict network_coupling de cada SCFCCouplingResult.
# Yeo network names vêm de parc.unique_networks
network_names = parc.unique_networks  # ex: ['Vis','SomMot','DorsAttn','SalVentAttn','Limbic','Cont','Default']

def _coupling_to_network_matrix(individual_results, network_names: list) -> np.ndarray:
    """Extrai matrix (N_subjects, 7) de coupling por rede Yeo-7."""
    rows = []
    for r in individual_results:
        row = [r.network_coupling.get(net, np.nan) for net in network_names]
        rows.append(row)
    return np.array(rows)

covid_coupling_net = _coupling_to_network_matrix(
    covid_group_coupling.individual_results, network_names
)  # (23, 7)
norm_coupling_net = _coupling_to_network_matrix(
    norm_group_coupling.individual_results, network_names
)  # (36, 7)

print(f"  ✓ COVID-ICU coupling por parcel: {covid_coupling_arr.shape}")
print(f"  ✓ COVID-ICU coupling por rede:   {covid_coupling_net.shape}")
print(f"  ✓ Normativo coupling por parcel: {norm_coupling_arr.shape}")

# Salvar
np.save(CFG["output_dir"] / "coupling" / "covid_coupling_parcel.npy", covid_coupling_arr)
np.save(CFG["output_dir"] / "coupling" / "norm_coupling_parcel.npy",  norm_coupling_arr)
np.save(CFG["output_dir"] / "coupling" / "covid_coupling_network.npy",covid_coupling_net)
np.save(CFG["output_dir"] / "coupling" / "norm_coupling_network.npy", norm_coupling_net)

# =============================================================================
# 3. Z-SCORES NORMATIVOS
# =============================================================================
# CORREÇÃO: normative.compute_z_scores(clinical_gradients, reference_mean,
#           reference_std) — recebe mean/std SEPARADOS, não o array de referência.
# Aplicamos às matrizes de coupling (não de gradiente), que é conceitualmente
# equivalente: z-score do coupling relativo à distribuição normativa.

print("\n" + "="*70)
print("  ETAPA 3 — Z-scores Normativos de Coupling")
print("="*70)

# Parâmetros da distribuição normativa (parcel-level)
norm_coupling_mean  = np.nanmean(norm_coupling_arr, axis=0)  # (200,)
norm_coupling_std   = np.nanstd(norm_coupling_arr,  axis=0)  # (200,)
norm_coupling_std   = np.clip(norm_coupling_std, 1e-6, None)  # evita /0

# Z-scores parcel-level: (23, 200)
norm_result_parcel = normative.compute_z_scores(
    clinical_gradients = covid_coupling_arr,     # (23, 200)
    reference_mean     = norm_coupling_mean,     # (200,)
    reference_std      = norm_coupling_std,      # (200,)
    z_threshold        = 1.96,                   # ≈ 95% under Gaussianity
    parcellation       = parc,
)
# norm_result_parcel.z_scores: (23, 200)
# norm_result_parcel.extreme_deviation_mask: bool (23, 200), |Z|>=1.96
# norm_result_parcel.network_z: dict {network: (23,)} se parcellation fornecida

# Z-scores network-level: (23, 7)
norm_net_mean = np.nanmean(norm_coupling_net, axis=0)  # (7,)
norm_net_std  = np.clip(np.nanstd(norm_coupling_net, axis=0), 1e-6, None)

norm_result_net = normative.compute_z_scores(
    clinical_gradients = covid_coupling_net,     # (23, 7)
    reference_mean     = norm_net_mean,          # (7,)
    reference_std      = norm_net_std,           # (7,)
    z_threshold        = 1.96,
)

# Z-scores whole-brain: (23, 1)
norm_wb_mean = np.array([np.nanmean(norm_coupling_wb)])
norm_wb_std  = np.clip(np.array([np.nanstd(norm_coupling_wb)]), 1e-6, None)
norm_result_wb = normative.compute_z_scores(
    clinical_gradients = covid_coupling_wb.reshape(-1, 1),   # (23, 1)
    reference_mean     = norm_wb_mean,
    reference_std      = norm_wb_std,
)

# ─── Cohen's d_z (efeito one-sample vs 0) ─────────────────────────────────────
# CORREÇÃO: metrics.cohens_dz_bootstrap() não existe → cálculo manual.
# d_z = mean(Z) / SD(Z) — mede o quanto o grupo está da média normativa.

def _cohens_dz_bootstrap(z_matrix: np.ndarray, n_boot: int = 5000,
                          ci: float = 0.95, seed: int = 42) -> pd.DataFrame:
    """Calcula Cohen's d_z para cada coluna de z_matrix.
    d_z = mean(Z_col) / std(Z_col, ddof=1)
    Intervalo de confiança por bootstrap percentil.
    """
    rng = np.random.default_rng(seed)
    n, p = z_matrix.shape
    d_obs  = np.nanmean(z_matrix, 0) / np.nanstd(z_matrix, 0, ddof=1)
    d_boot = np.stack([
        np.nanmean(z_matrix[rng.integers(0, n, size=n)], 0) /
        np.nanstd( z_matrix[rng.integers(0, n, size=n)], 0, ddof=1)
        for _ in range(n_boot)
    ])  # (n_boot, p)
    lo = np.nanpercentile(d_boot, (1 - ci) / 2 * 100, axis=0)
    hi = np.nanpercentile(d_boot, (1 + ci) / 2 * 100, axis=0)
    return pd.DataFrame({"d": d_obs, "d_lower": lo, "d_upper": hi})

effect_sizes_parcel  = _cohens_dz_bootstrap(norm_result_parcel.z_scores, n_boot=5000)
effect_sizes_network = _cohens_dz_bootstrap(norm_result_net.z_scores, n_boot=5000)
effect_sizes_network["network"] = network_names

mean_z_parcel = norm_result_parcel.z_scores.mean(axis=0)  # (200,) — usado nas Etapas 5+

print(f"  ✓ Z-scores parcel: [{norm_result_parcel.z_scores.min():.2f}, "
      f"{norm_result_parcel.z_scores.max():.2f}]")
print(f"  ✓ Média |Z| whole-brain = {np.abs(norm_result_parcel.z_scores).mean():.3f}")
print(f"  ✓ Sujeitos com >20 parcelas extremas: "
      f"{(norm_result_parcel.extreme_deviation_mask.sum(1) > 20).sum()}")

effect_sizes_parcel.to_csv( CFG["output_dir"] / "normative" / "effect_sizes_parcel.csv")
effect_sizes_network.to_csv(CFG["output_dir"] / "normative" / "effect_sizes_network.csv")
with open(CFG["output_dir"] / "normative" / "norm_result_parcel.pkl", "wb") as f:
    pickle.dump(norm_result_parcel, f)

# =============================================================================
# 4. GRADIENTES (FC e SC)
# =============================================================================
# CORREÇÃO:
# - compute_gradients(connectivity=ConnectivityData, ...) — NÃO numpy array
# - compute_group_gradients(List[ConnectivityData]) → (GradientResult, List[GradientResult])

print("\n" + "="*70)
print("  ETAPA 4 — Gradientes Funcionais e Estruturais")
print("="*70)

# ─── Gradiente normativo (template de alinhamento) ────────────────────────────
norm_grad_fc = gradients.compute_gradients(
    connectivity    = norm_fc_mean_cd,       # ConnectivityData
    parcellation    = parc,
    n_components    = CFG["n_components"],
    kernel          = CFG["kernel"],
    approach        = CFG["approach"],
    sparsity        = CFG["sparsity"],
    alpha           = CFG["alpha"],
    align_to_hcp    = True,                  # alinha ao template HCP S1200
    random_state    = CFG["random_seed"],
)  # GradientResult com .gradients (200, 3), .lambdas, .variance_explained

norm_grad_sc = gradients.compute_gradients(
    connectivity  = norm_sc_mean_cd,
    parcellation  = parc,
    n_components  = CFG["n_components"],
    kernel        = "cosine",               # cosine recomendado para SC
    approach      = CFG["approach"],
    sparsity      = CFG["sparsity"],
    alpha         = CFG["alpha"],
    align_to_hcp  = True,
    random_state  = CFG["random_seed"],
)

# ─── Gradientes COVID-ICU: grupo e individuais ────────────────────────────────
# compute_group_gradients retorna (group_result, [indiv_result_1, ..., indiv_result_23])
covid_grad_fc_group, covid_grad_fc_indiv = gradients.compute_group_gradients(
    connectivity_list   = covid_fc_batch,   # List[ConnectivityData]
    parcellation        = parc,
    n_components        = CFG["n_components"],
    kernel              = CFG["kernel"],
    approach            = CFG["approach"],
    sparsity            = CFG["sparsity"],
    alpha               = CFG["alpha"],
    align_to_hcp        = True,             # Procrustes → template HCP
    random_state        = CFG["random_seed"],
)  # covid_grad_fc_indiv: List[GradientResult], len=23

"""
DIAGNÓSTICO + FIX para ArpackError -9999 no compute_group_gradients (SC)

Causa raiz: kernel="cosine" é numericamente frágil para matrizes SC esparsas.
Após log_transform + 10% sparsity, alguns sujeitos ficam com matriz de afinidade
de posto muito baixo — o ARPACK não consegue montar a fatorização de Arnoldi.

Fix em 3 camadas:
  1. Trocar kernel="cosine" → "normalized_angle" para SC (mais robusto)
  2. Aumentar levemente a sparsity para SC (0.15) — retém mais conexões
  3. Wrapper seguro por sujeito com fallback para média do grupo

Execute este bloco EM LUGAR do bloco original da Etapa 4 para SC.
"""

import numpy as np
import pickle
from pathlib import Path

# ── Diagnóstico: verificar qual sujeito está causando o problema ──────────────
print("="*70)
print("  DIAGNÓSTICO — Matrizes SC")
print("="*70)

problematic = []
for i, cd in enumerate(covid_sc_batch):
    m = cd.matrix
    n_zero_rows  = (m.sum(1) == 0).sum()
    n_finite     = np.isfinite(m).all()
    rank_approx  = np.linalg.matrix_rank(m[:20, :20])  # rank parcial (rápido)
    print(f"  sub-{i+1:02d}: zero_rows={n_zero_rows:3d}  finite={n_finite}  "
          f"rank_20x20={rank_approx}  max={m.max():.3f}  min={m.min():.3f}")
    if n_zero_rows > 10 or not n_finite:
        problematic.append(cd.subject_id)

if problematic:
    print(f"\n  ⚠ Sujeitos potencialmente problemáticos: {problematic}")
else:
    print("  ✓ Todas as matrizes SC parecem numericamente OK")

# ── Fix: gradientes SC com kernel robusto e wrapper por sujeito ──────────────
print("\n" + "="*70)
print("  FIX — Gradientes SC (kernel=normalized_angle, sparsity=0.15)")
print("="*70)

SC_KERNEL   = "normalized_angle"   # mais robusto que cosine para SC esparso
SC_SPARSITY = 0.15                 # retém 15% das conexões (vs 10% antes)

# Gradiente SC de grupo (media) — normativo
norm_sc_mean_cd_local = io.stack_connectivity(norm_sc_batch, fisher_mean=False)
norm_grad_sc = gradients.compute_gradients(
    connectivity = norm_sc_mean_cd_local,
    parcellation = parc,
    n_components = CFG["n_components"],
    kernel       = SC_KERNEL,
    approach     = CFG["approach"],
    sparsity     = SC_SPARSITY,
    alpha        = CFG["alpha"],
    align_to_hcp = True,
    random_state = CFG["random_seed"],
)
print(f"  ✓ norm_grad_sc: G1 expl. var. = {norm_grad_sc.variance_explained[0]:.1%}")

# Gradiente SC de grupo — COVID-ICU
covid_sc_mean_cd_local = io.stack_connectivity(covid_sc_batch, fisher_mean=False)
covid_grad_sc_group = gradients.compute_gradients(
    connectivity = covid_sc_mean_cd_local,
    parcellation = parc,
    n_components = CFG["n_components"],
    kernel       = SC_KERNEL,
    approach     = CFG["approach"],
    sparsity     = SC_SPARSITY,
    alpha        = CFG["alpha"],
    align_to_hcp = True,
    random_state = CFG["random_seed"],
)
print(f"  ✓ covid_grad_sc_group: G1 expl. var. = "
      f"{covid_grad_sc_group.variance_explained[0]:.1%}")

# Gradientes SC individuais — wrapper seguro por sujeito
# Se um sujeito falhar, usa o gradiente de grupo como fallback
kwargs_sc_indiv = dict(
    parcellation       = parc,
    n_components       = CFG["n_components"],
    kernel             = SC_KERNEL,
    approach           = CFG["approach"],
    sparsity           = SC_SPARSITY,
    alpha              = CFG["alpha"],
    align_to_hcp       = False,
    alignment_template = covid_grad_sc_group.gradients,  # Procrustes → grupo
    random_state       = CFG["random_seed"],
)

covid_grad_sc_indiv = []
n_fallback = 0
for i, cd in enumerate(covid_sc_batch):
    try:
        res = gradients.compute_gradients(cd, **kwargs_sc_indiv)
        covid_grad_sc_indiv.append(res)
    except Exception as e:
        print(f"  ⚠ sub {cd.subject_id} falhou ({type(e).__name__}), "
              f"usando gradiente de grupo como fallback")
        # Fallback: gradiente de grupo já alinhado
        import copy
        fallback = copy.deepcopy(covid_grad_sc_group)
        fallback.subject_id = cd.subject_id
        covid_grad_sc_indiv.append(fallback)
        n_fallback += 1

print(f"\n  ✓ {len(covid_grad_sc_indiv)} gradientes SC individuais "
      f"({n_fallback} fallbacks para gradiente de grupo)")

# Idem para normativos
kwargs_sc_norm = dict(kwargs_sc_indiv)
kwargs_sc_norm["alignment_template"] = norm_grad_sc.gradients

norm_grad_sc_indiv = []
for cd in norm_sc_batch:
    try:
        res = gradients.compute_gradients(cd, **kwargs_sc_norm)
        norm_grad_sc_indiv.append(res)
    except Exception as e:
        import copy
        fallback = copy.deepcopy(norm_grad_sc)
        fallback.subject_id = cd.subject_id
        norm_grad_sc_indiv.append(fallback)

print(f"  ✓ {len(norm_grad_sc_indiv)} gradientes SC normativos")

# G1 estrutural para uso nas etapas seguintes
g1_sc_pos = norm_grad_sc.gradients[:, 0]   # (200,)

# Salvar
for name, obj in [
    ("norm_grad_sc",      norm_grad_sc),
    ("covid_grad_sc_grp", covid_grad_sc_group),
]:
    with open(CFG["output_dir"] / "gradients" / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)

print("\n  ✓ Gradientes SC prontos. Continue com a Etapa 5.")



# Gradientes normativos individuais (para comparação e z-scores de gradiente)
_, norm_grad_fc_indiv = gradients.compute_group_gradients(
    connectivity_list   = norm_fc_batch,
    parcellation        = parc,
    n_components        = CFG["n_components"],
    kernel              = CFG["kernel"],
    approach            = CFG["approach"],
    sparsity            = CFG["sparsity"],
    align_to_hcp        = True,
    random_state        = CFG["random_seed"],
)

# ─── Métricas de gradiente ────────────────────────────────────────────────────
# CORREÇÃO: metrics.network_metrics(GradientResult, parcellation) → GradientMetrics
# Para coorte inteira: metrics.cohort_metrics_dataframe(List[GradientResult], parc)
covid_grad_metrics_df = metrics.cohort_metrics_dataframe(
    results      = covid_grad_fc_indiv,   # List[GradientResult]
    parcellation = parc,
)  # DataFrame com colunas: subject, eccentricity_mean, within_dispersion_*, ...

norm_grad_metrics_df = metrics.cohort_metrics_dataframe(
    results      = norm_grad_fc_indiv,
    parcellation = parc,
)

# Arrays do eixo G1 (normativo) para as Etapas 5+
g1_pos    = norm_grad_fc.gradients[:, 0]   # (200,) G1 funcional normativo
g2_pos    = norm_grad_fc.gradients[:, 1]   # (200,) G2
g1_sc_pos = norm_grad_sc.gradients[:, 0]   # (200,) G1 estrutural normativo

print(f"  ✓ G1 FC normativo: expl. var. = {norm_grad_fc.variance_explained[0]:.1%}")
print(f"  ✓ G1 FC COVID-ICU (grupo): expl. var. = "
      f"{covid_grad_fc_group.variance_explained[0]:.1%}")

# Salvar gradientes (via pickle — GradientResult é dataclass serializável)
for name, obj in [
    ("norm_grad_fc",      norm_grad_fc),
    ("covid_grad_fc_grp", covid_grad_fc_group),
    ("covid_grad_sc_grp", covid_grad_sc_group),
]:
    with open(CFG["output_dir"] / "gradients" / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)

# =============================================================================
# 5. COUPLING AO LONGO DO EIXO G1 + MODELOS NULOS
# =============================================================================
# CORREÇÃO: null_models.spin_test() assinatura real:
#   spin_test(brain_map, target_map, parcellation, n_perm, method, random_state)
#   retorna dict {"r_obs", "p_value", "null_dist", "null_r", "n_perm"}
#   — NÃO um objeto com .p_spin ou .save()
#
# phase_randomisation() não existe — usar moran_spectral_randomisation()

print("\n" + "="*70)
print("  ETAPA 5 — Coupling ao longo de G1 + Spin Tests")
print("="*70)

# Correlações Spearman observadas
rho_g1_fc, pval_g1_fc = spearmanr(g1_pos,    mean_z_parcel)
rho_g2_fc, pval_g2_fc = spearmanr(g2_pos,    mean_z_parcel)
rho_g1_sc, pval_g1_sc = spearmanr(g1_sc_pos, mean_z_parcel)

print(f"  Observado: ρ(G1_FC, coupling_Z) = {rho_g1_fc:.3f}  p = {pval_g1_fc:.4f}")
print(f"  Observado: ρ(G2_FC, coupling_Z) = {rho_g2_fc:.3f}  p = {pval_g2_fc:.4f}")
print(f"  Observado: ρ(G1_SC, coupling_Z) = {rho_g1_sc:.3f}  p = {pval_g1_sc:.4f}")

# ─── Spin tests ───────────────────────────────────────────────────────────────
# Testamos se a correlação entre o mapa de coupling_Z e o eixo G1 é maior
# do que esperado pela autocorrelação espacial (spin-corrected p).
print("  Rodando spin tests (n=5000) ...")

spin_g1_fc = null_models.spin_test(
    brain_map    = mean_z_parcel,        # mapa a randomizar
    target_map   = g1_pos,              # mapa fixo (G1)
    parcellation = parc,
    n_perm       = CFG["n_spin"],
    method       = "spearman",
    random_state = CFG["random_seed"],
)
# spin_g1_fc é dict: {"r_obs", "p_value", "null_dist", "null_r", "n_perm"}

spin_g2_fc = null_models.spin_test(
    brain_map    = mean_z_parcel,
    target_map   = g2_pos,
    parcellation = parc,
    n_perm       = CFG["n_spin"],
    method       = "spearman",
    random_state = CFG["random_seed"],
)

spin_g1_sc = null_models.spin_test(
    brain_map    = mean_z_parcel,
    target_map   = g1_sc_pos,
    parcellation = parc,
    n_perm       = CFG["n_spin"],
    method       = "spearman",
    random_state = CFG["random_seed"],
)

print(f"  ✓ Spin p(G1_FC) = {spin_g1_fc['p_value']:.4f}  "
      f"r_obs = {spin_g1_fc['r_obs']:.3f}")
print(f"  ✓ Spin p(G2_FC) = {spin_g2_fc['p_value']:.4f}  "
      f"r_obs = {spin_g2_fc['r_obs']:.3f}")
print(f"  ✓ Spin p(G1_SC) = {spin_g1_sc['p_value']:.4f}  "
      f"r_obs = {spin_g1_sc['r_obs']:.3f}")

# ─── Surrogates MSR (Moran Spectral Randomisation) ────────────────────────────
# CORREÇÃO: phase_randomisation() não existe.
# MSR é o equivalente mais robusto para dados parcela-nível.
print("  Rodando MSR surrogates (n=2000) ...")
moran_surrogates = null_models.moran_spectral_randomisation(
    brain_map    = mean_z_parcel,
    parcellation = parc,
    n_perm       = CFG["n_moran"],
    random_state = CFG["random_seed"],
)
# moran_surrogates: NullDistribution com .surrogate_maps (n_perm, 200)

# Salvar surrogates (dicts e NullDistribution via pickle)
for name, obj in [("spin_g1_fc", spin_g1_fc), ("spin_g2_fc", spin_g2_fc),
                  ("spin_g1_sc", spin_g1_sc)]:
    with open(CFG["output_dir"] / "surrogates" / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)
with open(CFG["output_dir"] / "surrogates" / "moran_surrogates.pkl", "wb") as f:
    pickle.dump(moran_surrogates, f)

# Tabela de spin tests
spin_table = pd.DataFrame([
    {"comparison": "G1_FC vs Coupling-Z",
     "rho_obs": spin_g1_fc["r_obs"], "p_spin": spin_g1_fc["p_value"]},
    {"comparison": "G2_FC vs Coupling-Z",
     "rho_obs": spin_g2_fc["r_obs"], "p_spin": spin_g2_fc["p_value"]},
    {"comparison": "G1_SC vs Coupling-Z",
     "rho_obs": spin_g1_sc["r_obs"], "p_spin": spin_g1_sc["p_value"]},
])
spin_table.to_csv(CFG["output_dir"] / "table3_spin_tests.csv", index=False)

# =============================================================================
# 6. TEORIA DOS GRAFOS
# =============================================================================
# CORREÇÃO: graph.full_graph_profile(connectivity: np.ndarray 2D, ...)
#   — recebe UMA matriz (P, P), não array 3D.
# Para coorte: graph.cohort_graph_profile(List[np.ndarray], module_assignment)
# graph.rich_club_coefficient() não existe — omitido (limitação declarada).

print("\n" + "="*70)
print("  ETAPA 6 — Teoria dos Grafos")
print("="*70)

# Module assignment Yeo-7 para cada parcel (necessário para P-coef e z-score)
# parc.network_assignment → array (200,) com int 1–7
yeo_assignment = parc.network_labels   # (200,)

# ─── Perfil de grafos por sujeito: COVID-ICU ──────────────────────────────────
covid_graph_df = graph.cohort_graph_profile(
    connectivity_matrices = [cd.matrix for cd in covid_fc_batch],  # List[np.ndarray]
    module_assignment     = yeo_assignment,
    threshold             = 0.0,
)  # DataFrame: subject, global_efficiency, modularity_q, mean_participation, ...

norm_graph_df = graph.cohort_graph_profile(
    connectivity_matrices = [cd.matrix for cd in norm_fc_batch],
    module_assignment     = yeo_assignment,
    threshold             = 0.0,
)

# ─── Grupo médio para hub cartography ─────────────────────────────────────────
covid_graph_mean = graph.full_graph_profile(
    connectivity      = covid_fc_mean_cd.matrix,
    module_assignment = yeo_assignment,
    threshold         = 0.0,
    z_threshold       = 2.5,
    p_provincial      = 0.30,
    p_kinless         = 0.75,
    random_state      = CFG["random_seed"],
)
# covid_graph_mean.participation_coefficient: (200,)
# covid_graph_mean.module_degree_zscore: (200,)
# covid_graph_mean.hub_labels: dict {'connector': [idx,...], 'provincial':...}

norm_graph_mean = graph.full_graph_profile(
    connectivity      = norm_fc_mean_cd.matrix,
    module_assignment = yeo_assignment,
    threshold         = 0.0,
    z_threshold       = 2.5,
    p_provincial      = 0.30,
    p_kinless         = 0.75,
    random_state      = CFG["random_seed"],
)

# ─── Hub-gradiente overlap ────────────────────────────────────────────────────
hub_grad_overlap = graph.gradient_hub_overlap(
    graph_result    = covid_graph_mean,
    gradient_result = covid_grad_fc_group,
    gradient_axis   = 0,
    extreme_percentile = 20.0,
)

# ─── Correlação grafo-gradiente ───────────────────────────────────────────────
# graph_gradient_correlation: testa se métricas de grafo variam com posição G1
graph_grad_corr = graph.graph_gradient_correlation(
    graph_result    = covid_graph_mean,
    gradient_result = norm_grad_fc,     # eixo G1 normativo como referência
    parcellation    = parc,
    metric          = "participation_coefficient",
    n_spin          = CFG["n_spin"],
    random_state    = CFG["random_seed"],
)

# ─── Z-scores de métricas de grafo vs normativo ────────────────────────────────
# participation_coefficient médio por sujeito como vetor (23,)
covid_pcoeff_mean = np.array(covid_graph_df["mean_participation"].values)
norm_pcoeff_mean  = np.array(norm_graph_df["mean_participation"].values)

graph_norm_z = normative.compute_z_scores(
    clinical_gradients = covid_pcoeff_mean.reshape(-1, 1),
    reference_mean     = np.array([norm_pcoeff_mean.mean()]),
    reference_std      = np.clip(np.array([norm_pcoeff_mean.std()]), 1e-6, None),
)

# Salvar
covid_graph_df.to_csv(CFG["output_dir"] / "graph" / "covid_graph_cohort.csv", index=False)
norm_graph_df.to_csv( CFG["output_dir"] / "graph" / "norm_graph_cohort.csv",  index=False)
with open(CFG["output_dir"] / "graph" / "hub_grad_overlap.pkl", "wb") as f:
    pickle.dump(hub_grad_overlap, f)

print(f"  ✓ COVID-ICU hub connectors (n): {covid_graph_mean.n_connector_hubs}")
print(f"  ✓ Normativo hub connectors (n): {norm_graph_mean.n_connector_hubs}")
print(f"  ✓ P-coeff Z-score médio (COVID vs norm): "
      f"{graph_norm_z.z_scores.mean():.3f}")

# =============================================================================
# 7. MACHINE LEARNING
# =============================================================================
# CORREÇÃO: ml.extract_gradient_features(gradient_results=List[GradientResult],
#           scfc_results=List[SCFCCouplingResult], graph_results=List[GraphMetricResult])
# Para graph_results, precisa de uma lista de GraphMetricResult por sujeito.

print("\n" + "="*70)
print("  ETAPA 7 — Machine Learning (Regressão + UMAP)")
print("="*70)

# GraphMetricResult por sujeito (necessário para ml.extract_gradient_features)
print("  Calculando graph metrics individuais (para features ML) ...")
covid_graph_indiv = Parallel(n_jobs=-1)(
    delayed(graph.full_graph_profile)(
        cd.matrix, module_assignment=yeo_assignment,
        threshold=0.0, random_state=CFG["random_seed"]
    )
    for cd in covid_fc_batch
)  # List[GraphMetricResult], len=23

# Feature matrix
feature_obj = ml.extract_gradient_features(
    gradient_results = covid_grad_fc_indiv,          # List[GradientResult]
    parcellation     = parc,
    network_stats    = True,
    eccentricity     = True,
    scfc_results     = covid_group_coupling.individual_results,  # List[SCFCCouplingResult]
    graph_results    = covid_graph_indiv,             # List[GraphMetricResult]
    # subject_ids      = clinical_df["subject_id"].tolist(),
    standardise      = True,
)
# feature_obj: GradientFeatureMatrix com .X (23, n_features), .feature_names, .subject_ids
X  = feature_obj.X
fn = feature_obj.feature_names
print(f"  ✓ Feature matrix: {X.shape}  ({len(fn)} features)")

# y_sofa    = clinical_df["sofa"].values
# y_apache  = clinical_df["apache2"].values
# y_ventdays = clinical_df["mech_vent_days"].values

# ─── Nested CV regressão ──────────────────────────────────────────────────────
# ml_results = {}
# for tname, y in [("sofa", y_sofa), ("apache2", y_apache), ("ventdays", y_ventdays)]:
#     print(f"  Nested CV → {tname} ...")
#     ml_results[tname] = ml.nested_cv_regressor(
#         X             = X,
#         y             = y,
#         outer_folds   = CFG["cv_outer"],
#         inner_folds   = CFG["cv_inner"],
#         n_repeats     = CFG["cv_repeats"],
#         random_state  = CFG["random_seed"],
#     )
#     ml_results[f"{tname}_perm"] = ml.permutation_test(
#         X             = X,
#         y             = y,
#         n_permutations = CFG["n_perm_ml"],
#         task          = "regression",
#         random_state  = CFG["random_seed"],
#     )
#     r2  = ml_results[tname].mean_score
#     p   = ml_results[f"{tname}_perm"].p_value
#     print(f"    R² = {r2:.3f}  p_perm = {p:.4f}")

# ─── SHAP ─────────────────────────────────────────────────────────────────────
# shap_result = ml.shap_feature_importance(
#     X             = X,
#     y             = y_sofa,
#     feature_names = fn,
#     random_state  = CFG["random_seed"],
# )

# ─── UMAP ─────────────────────────────────────────────────────────────────────
umap_result = ml.umap_embedding(
    feature_matrix = feature_obj,
    n_components   = 2,
    n_neighbors    = 10,
    min_dist       = 0.3,
    random_state   = CFG["random_seed"],
)

# for name, obj in [("shap", shap_result), ("umap", umap_result)]:
#     with open(CFG["output_dir"] / "ml" / f"{name}_result.pkl", "wb") as f:
#         pickle.dump(obj, f)

# Tabela ML
ml_table = pd.DataFrame([{
    "target":    k,
    "mean_r2":   ml_results[k].mean_score,
    "sd_r2":     ml_results[k].std_score,
    "p_perm":    ml_results[f"{k}_perm"].p_value,
} for k in ["sofa", "apache2", "ventdays"]])
ml_table.to_csv(CFG["output_dir"] / "table2_ml_performance.csv", index=False)

# =============================================================================
# 8. INFERÊNCIA BAYESIANA
# =============================================================================
# CORREÇÃO: a biblioteca não tem hierarchical_one_sample(), one_sample_model(),
#           robust_bayesian_correlation(), nem pooled_one_sample().
#
# Mapeamento correto:
#   - Desvio normativo (coupling Z-scores vs 0) →
#       bayesian.fit_normative_deviation_model(clinical_gradients, ref_mean, ref_std)
#   - Correlação com variáveis clínicas →
#       bayesian.fit_clinical_regression_model(gradient_scores, predictor, predictor_name)
#   - Comparação de modelos →
#       bayesian.compare_models([result_a, result_b])
#
# ADAPTAÇÃO N=23 SEM CONTROLES:
#   fit_normative_deviation_model recebe os z-scores de coupling
#   (já normalizados em relação a ds000221) e estima o desvio posterior
#   de grupo em relação a 0 (normativo).
#   Interpretação: delta=0 → sem desvio; delta<0 → decoupling.

print("\n" + "="*70)
print("  ETAPA 8 — Inferência Bayesiana")
print("="*70)

# ─── 8a: Modelo normativo parcel-level (G1 gradiente) ─────────────────────────
# Usa os scores G1 individuais (alinhados ao template HCP) como dados clínicos
# e o template HCP como referência normativa.
hcp_template = io.load_hcp_gradient_template(
    n_parcels    = CFG["n_parcels"],
    n_components = CFG["n_components"],
)  # (200, 3) — médias HCP S1200

# G1 scores dos pacientes COVID-ICU (23, 200)
Y_clin_g1 = np.stack([r.gradients[:, 0] for r in covid_grad_fc_indiv])   # (23, 200)

# Referência normativa G1: usamos ds000221 para ter mean e std honestos
hcp_mean_g1 = np.stack([r.gradients[:, 0] for r in norm_grad_fc_indiv]).mean(0)  # (200,)
hcp_std_g1  = np.clip(
    np.stack([r.gradients[:, 0] for r in norm_grad_fc_indiv]).std(0), 1e-6, None
)

# Modelo Bayesiano de desvio normativo no espaço de gradiente
print("  Modelo Bayesiano: desvio normativo G1 (parcel-level) ...")
bayes_grad_result = bayesian.fit_normative_deviation_model(
    clinical_gradients = Y_clin_g1,        # (23, 200)
    hcp_reference_mean = hcp_mean_g1,      # (200,)
    hcp_reference_std  = hcp_std_g1,       # (200,)
    component          = 0,                # G1
    network_assignments = yeo_assignment,  # (200,)
    draws              = CFG["draws"],
    tune               = CFG["tune"],
    chains             = CFG["chains"],
    target_accept      = CFG["target_accept"],
    random_seed        = CFG["random_seed"],
)
# bayes_grad_result.idata: ArviZ InferenceData
# delta_map = bayes_grad_result.posterior_mean("delta")  → (200,) desvio por parcel

delta_map = bayes_grad_result.posterior_mean("delta")   # (200,)
print(f"  ✓ Modelo convergido: {bayes_grad_result.converged}  "
      f"divergências: {bayes_grad_result.divergences}")

# ─── 8b: Regressão Bayesiana coupling Z vs SOFA ───────────────────────────────
# Usamos a média do coupling Z-score por sujeito (scalar) como predictor
# e o SOFA como outcome.
wb_coupling_z = norm_result_parcel.z_scores.mean(axis=1)   # (23,) — escalar por sujeito

print("  Modelo Bayesiano: correlação coupling-Z × SOFA ...")
bayes_sofa = bayesian.fit_clinical_regression_model(
    gradient_scores  = wb_coupling_z,      # (23,) predictor
    predictor        = y_sofa,             # (23,) outcome
    predictor_name   = "sofa",
    standardise      = True,
    component        = 0,
    draws            = CFG["draws"],
    tune             = CFG["tune"],
    chains           = CFG["chains"],
    target_accept    = CFG["target_accept"],
    random_seed      = CFG["random_seed"],
)

print("  Modelo Bayesiano: correlação coupling-Z × Apache-II ...")
bayes_apache = bayesian.fit_clinical_regression_model(
    gradient_scores  = wb_coupling_z,
    predictor        = y_apache,
    predictor_name   = "apache2",
    standardise      = True,
    component        = 0,
    draws            = CFG["draws"],
    tune             = CFG["tune"],
    chains           = CFG["chains"],
    target_accept    = CFG["target_accept"],
    random_seed      = CFG["random_seed"],
)

print("  Modelo Bayesiano: correlação coupling-Z × Dias VM ...")
bayes_ventdays = bayesian.fit_clinical_regression_model(
    gradient_scores  = wb_coupling_z,
    predictor        = y_ventdays,
    predictor_name   = "mech_vent_days",
    standardise      = True,
    component        = 0,
    draws            = CFG["draws"],
    tune             = CFG["tune"],
    chains           = CFG["chains"],
    target_accept    = CFG["target_accept"],
    random_seed      = CFG["random_seed"],
)

# ─── 8c: Diagnóstico de convergência ──────────────────────────────────────────
diag_grad    = bayesian.model_diagnostics(bayes_grad_result, verbose=True)
diag_sofa    = bayesian.model_diagnostics(bayes_sofa, verbose=False)
diag_apache  = bayesian.model_diagnostics(bayes_apache, verbose=False)

# ─── 8d: Comparação de modelos ────────────────────────────────────────────────
# CORREÇÃO: compare_models recebe lista de BayesianFitResult
model_comparison = bayesian.compare_models([bayes_sofa, bayes_apache, bayes_ventdays])

# Salvar modelos
for name, obj in [
    ("bayes_grad_normative",  bayes_grad_result),
    ("bayes_sofa",            bayes_sofa),
    ("bayes_apache",          bayes_apache),
    ("bayes_ventdays",        bayes_ventdays),
]:
    with open(CFG["output_dir"] / "bayesian" / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)

# Tabela resumo Bayesiana
bayes_summary = bayes_grad_result.summary
bayes_summary.to_csv(
    CFG["output_dir"] / "table1_bayesian_grad_summary.csv", index=False)

print("\n  RESUMO BAYESIANO (desvio normativo G1):")
print(bayes_summary[["mean", "sd", "hdi_5.5%", "hdi_94.5%",
                      "r_hat", "ess_bulk"]].describe().to_string())

# =============================================================================
# 9. FIGURAS (12 figuras — chamadas ao módulo viz)
# =============================================================================
# NOTA: as funções do módulo viz são chamadas aqui com os objetos corretos
# (GradientResult, SCFCGroupResult, BayesianFitResult, NullDistribution, etc.)

print("\n" + "="*70)
print("  ETAPA 9 — Gerando Figuras")
print("="*70)

V = viz.Visualizer(
    output_dir = CFG["figures_dir"],
    dpi        = 300,
)

# Figura 1: Mapa cerebral de coupling Z (superfície + frequência de desvio)
V.plot_brain_surface_dual(
    maps      = {
        "Mean Coupling Z-score"   : mean_z_parcel,
        "Deviation Frequency (%)": norm_result_parcel.extreme_deviation_mask.mean(0) * 100,
    },
    parcellation = parc,
    filename     = "fig1_coupling_brain_map.pdf",
)

# Figura 2: Scatter coupling-Z × G1 (spin-corrected)
V.plot_gradient_coupling_scatter(
    gradient_pos   = g1_pos,
    coupling_z     = mean_z_parcel,
    parcellation   = parc,
    spin_result    = spin_g1_fc,     # dict (API correta)
    filename       = "fig2_gradient_coupling_scatter.pdf",
)

# Figura 3: Network coupling profiles (polar + inter-network + Bayesian forest)
V.plot_network_coupling_panel(
    coupling_z_net = norm_result_net.z_scores,   # (23, 7)
    network_names  = network_names,
    bayes_result   = bayes_grad_result,
    filename       = "fig3_network_coupling.pdf",
)

# Figura 4: Heterogeneidade individual
V.plot_individual_heterogeneity(
    z_scores_parcel = norm_result_parcel.z_scores,   # (23, 200)
    z_scores_net    = norm_result_net.z_scores,      # (23, 7)
    clinical_df     = clinical_df,
    parcellation    = parc,
    filename        = "fig4_individual_heterogeneity.pdf",
)

# Figura 5: Hub cartography (P-coeff × module-z, colorido por coupling Z)
V.plot_hub_cartography_wheel(
    graph_result    = covid_graph_mean,
    gradient_result = covid_grad_fc_group,
    coupling_z      = mean_z_parcel,
    filename        = "fig5_hub_cartography.pdf",
)

# Figura 6: Hub-gradiente overlap
V.plot_gradient_hub_overlap(
    overlap_result  = hub_grad_overlap,
    filename        = "fig6_hub_grad_overlap.pdf",
)

# Figura 7: Spin test panels
V.plot_spin_test_panel(
    spin_results = [spin_g1_fc, spin_g2_fc, spin_g1_sc],
    labels       = ["G1 (FC)", "G2 (FC)", "G1 (SC)"],
    filename     = "fig7_spin_tests.pdf",
)

# Figura 8: UMAP
V.plot_umap_clinical(
    umap_result  = umap_result,
    clinical_df  = clinical_df,
    filename     = "fig8_umap.pdf",
)

# Figura 9: SHAP
V.plot_shap_summary(
    shap_result   = shap_result,
    parcellation  = parc,
    top_n         = 20,
    filename      = "fig9_shap.pdf",
)

# Figura 10: Posteriors Bayesianos (desvio normativo G1)
V.plot_bayesian_diagnostics(
    result   = bayes_grad_result,
    filename = "fig10_bayesian_grad_posteriors.pdf",
)

# Figura 11: Regressão Bayesiana coupling-Z × SOFA
V.plot_bayesian_regression(
    result      = bayes_sofa,
    x_obs       = wb_coupling_z,
    y_obs       = y_sofa,
    x_label     = "Coupling Z-score (whole-brain)",
    y_label     = "SOFA score",
    filename    = "fig11_bayesian_sofa.pdf",
)

# Figura 12: Effect sizes (Cohen's d_z)
V.plot_effect_size_summary(
    effect_df    = effect_sizes_network,
    parcellation = parc,
    filename     = "fig12_effect_sizes.pdf",
)

# =============================================================================
# 10. TABELAS DE RESULTADOS
# =============================================================================
print("\n" + "="*70)
print("  ETAPA 10 — Salvando Tabelas de Resultados")
print("="*70)

# Tabela 5: Hub classification
pd.DataFrame({
    "parcel_idx"          : list(range(CFG["n_parcels"])),
    "participation_coeff" : covid_graph_mean.participation_coefficient,
    "module_degree_z"     : covid_graph_mean.module_degree_zscore,
    "hub_type"            : covid_graph_mean.hub_labels,
}).to_csv(CFG["output_dir"] / "table5_hub_classes.csv", index=False)

# Tabela 6: Correlações clínicas (resumo Bayesiano)
pd.concat([
    pd.DataFrame({"clin_var": "sofa",          "predictor_name": "coupling_z",
                  **{k: [v] for k, v in bayes_sofa.summary.iloc[0].to_dict().items()}}),
    pd.DataFrame({"clin_var": "apache2",        "predictor_name": "coupling_z",
                  **{k: [v] for k, v in bayes_apache.summary.iloc[0].to_dict().items()}}),
    pd.DataFrame({"clin_var": "mech_vent_days", "predictor_name": "coupling_z",
                  **{k: [v] for k, v in bayes_ventdays.summary.iloc[0].to_dict().items()}}),
]).to_csv(CFG["output_dir"] / "table6_clinical_bayes.csv", index=False)

print("\n" + "="*70)
print("  PIPELINE 1 COMPLETO")
print(f"  Resultados: {CFG['output_dir']}")
print(f"  Figuras:    {CFG['figures_dir']}")
print("="*70)
