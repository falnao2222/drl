# =============================================================================
# MAIN.PY - Orchestration centrale du projet BRVM RL
# =============================================================================
"""
Point d'entrée unifié pour charger la configuration globale et orchestrer les
différents modules (pré-traitement, agrégation, copules, RL, etc.).
"""

import argparse
import os
from typing import List

from src.config import GlobalConfig, get_config


def available_modes() -> List[str]:
    """Expose les modes définis dans la configuration centrale."""
    return list(GlobalConfig().stock_picking.rebalancing_modes.keys())


def parse_args() -> argparse.Namespace:
    """Parse les arguments CLI standards du projet."""
    parser = argparse.ArgumentParser(
        description="BRVM Dynamic Portfolio Management - orchestrateur"
    )
    parser.add_argument(
        "--mode",
        default=os.environ.get("BRVM_MODE", "daily"),
        choices=available_modes(),
        help="Fréquence de rééquilibrage utilisée pour charger la configuration",
    )
    return parser.parse_args()


def show_config_summary(mode: str):
    """Affiche un bref résumé de la configuration chargée."""
    cfg = get_config(mode)
    print("\n=== CONFIGURATION CENTRALE ===")
    print(f"Projet        : {cfg.project_name}")
    print(f"Mode          : {mode}")
    print(f"Device        : {cfg.device}")
    print(f"Dossier data  : {cfg.data.base_path}")
    print(f"Dossier logs  : {cfg.paths.log_dir}")
    print(f"Dossier out   : {cfg.paths.output_dir}")
    print(f"Top-K actions : {cfg.stock_picking.top_k}")
    print(f"SAC (batch)   : {cfg.sac.batch_size}")
    print("==============================\n")
    return cfg


def main():
    args = parse_args()
    cfg = show_config_summary(args.mode)
    return cfg


if __name__ == "__main__":
    main()
