"""
Configuration centrale du projet BRVM Dynamic Portfolio Management.

Toutes les constantes requises par les modules (stock picking, copules,
environnement RL, etc.) sont regroupées ici afin d'assurer une source
unique de vérité et éviter les paramètres dispersés.
"""

import os
import torch
from dataclasses import dataclass, field

# -----------------------------------------------------------------------------
# 1️⃣ CHEMINS GÉNÉRAUX
# -----------------------------------------------------------------------------
BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_PATH, "data")
PROCESSED_PATH = os.path.join(BASE_PATH, "processed_data")
OUTPUT_PATH = os.path.join(BASE_PATH, "outputs")
LOG_PATH = os.path.join(BASE_PATH, "logs")

# Spécifique aux copules
COPULA_OUTPUT_PATH = os.path.join(OUTPUT_PATH, "copula_figures")
COPULA_LOG_PATH = os.path.join(LOG_PATH, "copula_diagnostics")

# Création automatique des répertoires
os.makedirs(COPULA_OUTPUT_PATH, exist_ok=True)
os.makedirs(COPULA_LOG_PATH, exist_ok=True)
os.makedirs(PROCESSED_PATH, exist_ok=True)
os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(LOG_PATH, exist_ok=True)

# -----------------------------------------------------------------------------
# 2️⃣ CLASSES DE CONFIGURATION
# -----------------------------------------------------------------------------
@dataclass
class PathConfig:
    """Chemins d'entrée/sortie standardisés pour l'ensemble du projet."""

    project_root: str = BASE_PATH
    data_dir: str = DATA_PATH
    processed_dir: str = PROCESSED_PATH
    output_dir: str = OUTPUT_PATH
    log_dir: str = LOG_PATH
    copula_output_dir: str = COPULA_OUTPUT_PATH
    copula_log_dir: str = COPULA_LOG_PATH


@dataclass
class DataConfig:
    """Paramètres relatifs aux jeux de données et fichiers sérialisés."""

    base_path: str = DATA_PATH
    processed_path: str = PROCESSED_PATH
    all_data_file: str = "all_data.pkl"
    dividends_file: str = "dividendes.pkl"
    fundamentals_file: str = "fundamentals_panel.pkl"
    index_file: str = "BRVMC.pkl"


@dataclass
class StockPickingConfig:
    """Configuration du module de sélection dynamique d'actifs."""

    top_k: int = 10
    window_size_weeks: int = 12
    weights: dict = field(default_factory=lambda: {
        "mu": 0.25, "sigma": 0.25, "L": 0.25, "D": 0.25
    })
    rebalancing_modes: dict = field(default_factory=lambda: {
        "daily": 1, "weekly": 7, "monthly": 30
    })


@dataclass
class EnvironmentConfig:
    """Paramètres financiers de l'environnement RL (coûts, CVaR, etc.)."""

    cvar_lambda: float = 0.1
    transaction_cost: float = 0.01
    initial_cash: float = 1_000_000
    max_steps: int = 252
    reward_mode: str = "cvar_adjusted"


@dataclass
class SACConfig:
    """Hyperparamètres principaux de l'agent Soft Actor-Critic."""

    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2
    batch_size: int = 256
    buffer_size: int = 1_000_000
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    hidden_dims: tuple = (256, 256)
    update_every: int = 1
    start_steps: int = 1000
    automatic_entropy_tuning: bool = True


@dataclass
class ExperimentConfig:
    """Découpage temporel et options de suivi lors des expériences."""

    periods: dict = field(default_factory=lambda: {
        "train": {"start": "2018-01-01", "end": "2022-12-31"},
        "validation": {"start": "2023-01-01", "end": "2023-12-31"},
        "test": {"start": "2024-01-01", "end": "2024-12-31"}
    })
    random_seed: int = 42
    save_checkpoints: bool = True
    save_best_model: bool = True
    log_interval: int = 10

# -----------------------------------------------------------------------------
# 🌐 3️⃣ PARAMÈTRES COPULA / GARCH / EVT
# -----------------------------------------------------------------------------
@dataclass
class CopulaConfig:
    """Paramètres GARCH / Copule / EVT."""

    # === Chemins ===
    copula_log_dir: str = COPULA_LOG_PATH
    copula_output_dir: str = COPULA_OUTPUT_PATH
    data_dir: str = PROCESSED_PATH

    # === Fenêtres et fichiers selon la fréquence ===
    windows: dict = field(default_factory=lambda: {
        "daily": 252,
        "weekly": 156,   # ~3 ans pour capturer les cycles BRVM
        "monthly": 60    # 5 ans pour la faible liquidité
    })
    file_map: dict = field(default_factory=lambda: {
        "daily": "all_data.pkl",
        "weekly": "all_data_weekly.pkl",
        "monthly": "all_data_monthly.pkl"
    })
    window_size: int = 252  # mis à jour dynamiquement

    top_k: int = 10
    num_scenarios: int = 1000


    # === GARCH ===
    garch_max_p: int = 5
    garch_max_q: int = 5
    min_obs_for_garch: int = 30
    distributions: list = field(default_factory=lambda: ["normal", "t", "skewt"])
    garch_types: list = field(default_factory=lambda: [
        "GARCH", "EGARCH", "ARCH", "HARCH"
    ])


    # === Copule ===
    copula_type: str = "vine"
    vine_structure: str = "regular"
    copula_families: list = field(default_factory=lambda: [
        "gaussian", "student", "clayton", "gumbel", "frank", "joe",
        "bb1", "bb6", "bb7", "bb8", "indep"
    ])
    copula_selection_criterion: str = "bic"
    copula_tree_criterion: str = "tau"
    tau_threshold: float = 0.08
    num_threads: int = 4

    # === EVT / KDE ===
    marginal_mode: str = "kde_evt"      # ⚙️ méthode de construction marginale
    kde_kernel: str = "gaussian"
    kde_bandwidth: float = 0.1
    evt_threshold: float = 0.95
    evt_tail_size: int = 200

    # === Options ===
    debug_mode: bool = True
    save_graphs: bool = True
    save_csv: bool = True
    save_models: bool = True

    # === Modes supportés ===
    modes: list = field(default_factory=lambda: ["daily", "weekly", "monthly"])

# -----------------------------------------------------------------------------
# 4️⃣ CONFIGURATION GLOBALE
# -----------------------------------------------------------------------------
@dataclass
class GlobalConfig:
    """Agrégateur regroupant toutes les sous-configurations du projet."""

    project_name: str = "BRVM_RL_Portfolio"
    device: str = field(default_factory=lambda: (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    ))
    seed: int = 42

    paths: PathConfig = field(default_factory=PathConfig)

    data: DataConfig = field(default_factory=DataConfig)
    stock_picking: StockPickingConfig = field(default_factory=StockPickingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    copula: CopulaConfig = field(default_factory=CopulaConfig)

# -----------------------------------------------------------------------------
# 5️⃣ INITIALISATION SELON LA FRÉQUENCE
# -----------------------------------------------------------------------------
def get_config(mode: str = "daily") -> GlobalConfig:
    """Retourne la configuration complète adaptée à la fréquence demandée."""
    cfg = GlobalConfig()
    if mode not in cfg.stock_picking.rebalancing_modes:
        raise ValueError(
            f"Mode '{mode}' invalide. Choisir parmi {list(cfg.stock_picking.rebalancing_modes.keys())}"
        )

    cfg.copula.window_size = cfg.copula.windows[mode]
    print(f"⚙️  Configuration chargée ({mode}) — rééquilibrage toutes les {cfg.stock_picking.rebalancing_modes[mode]} sessions.")
    print(f"🧠  Device utilisé : {cfg.device.upper()}")
    print(f"📊  Fenêtre Copule : {cfg.copula.window_size} périodes")
    return cfg

# -----------------------------------------------------------------------------
# 6️⃣ TEST LOCAL RAPIDE
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    for mode in ["daily", "weekly", "monthly"]:
        config = get_config(mode)
        print(f"\n=== CONFIGURATION {mode.upper()} ===")
        print(f"Projet : {config.project_name}")
        print(f"Device : {config.device}")
        print(f"Top-K  : {config.stock_picking.top_k}")
        print(f"Rééquilibrages : {config.stock_picking.rebalancing_modes}")
        print(f"Copule : {config.copula.copula_type} ({config.copula.vine_structure})")
        print(f"Scénarios : {config.copula.num_scenarios} — Fenêtre {config.copula.window_size} jours")
