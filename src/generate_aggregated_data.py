"""
Agrégation hebdomadaire et mensuelle des données BRVM.

Charge `all_data.pkl` (fréquence journalière) depuis `processed_data/`
et produit les équivalents weekly / monthly pour alimenter les modules
Copula/GARCH. Les chemins sont résolus via la configuration centrale.
"""

import os
import pickle
from datetime import datetime
from typing import Tuple

import pandas as pd
from tqdm import tqdm

from src.config import GlobalConfig


def aggregate_prices(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Agrège un DataFrame multi-colonnes (Ticker, Variable) à une fréquence donnée.

    Args:
        df: Données journalières multi-indexées (Ticker, Variable).
        freq: Code de resampling pandas (ex. 'W-FRI', 'M').

    Returns:
        DataFrame agrégé à la fréquence demandée.
    """
    agg_map = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }

    aggregated = {}

    for col in tqdm(df.columns, desc=f"Agrégation {freq}"):
        try:
            ticker, var = col if isinstance(col, tuple) else (col, "Close")
            var_lower = var.lower()
            if var_lower not in agg_map:
                continue

            series = df[col].dropna()
            if series.empty:
                continue

            method = agg_map[var_lower]
            resampled = getattr(series.resample(freq), method)().ffill()

            aggregated[col] = resampled
        except Exception as exc:
            print(f"[WARN] Échec agrégation pour {col}: {exc}")

    out_df = pd.DataFrame(aggregated).dropna(how="all")
    print(f"[INFO] {freq} : {out_df.shape[0]} périodes x {out_df.shape[1]} colonnes")
    return out_df


def run_aggregation() -> Tuple[str, str]:
    """
    Exécute l'agrégation weekly/monthly en s'appuyant sur la configuration globale.

    Returns:
        Tuple contenant les chemins des fichiers hebdomadaire et mensuel générés.
    """
    cfg = GlobalConfig()
    data_cfg = cfg.data
    cop_cfg = cfg.copula
    paths_cfg = cfg.paths

    log_dir = paths_cfg.log_dir
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "aggregation_log.txt")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n\n===== AGRÉGATION BRVM ({timestamp}) =====\n")

    data_dir = data_cfg.processed_path
    os.makedirs(data_dir, exist_ok=True)
    path_daily = os.path.join(data_dir, data_cfg.all_data_file)
    out_weekly = os.path.join(data_dir, cop_cfg.file_map["weekly"])
    out_monthly = os.path.join(data_dir, cop_cfg.file_map["monthly"])

    if not os.path.exists(path_daily):
        raise FileNotFoundError(f"Fichier introuvable : {path_daily}")

    with open(path_daily, "rb") as f:
        all_prices = pickle.load(f)

    print("\n===== AGRÉGATION DES DONNÉES BRVM =====")
    print(
        f"[INFO] Données journalières chargées : "
        f"{all_prices.shape[0]} lignes x {all_prices.shape[1]} colonnes"
    )
    print("[INFO] Conversion vers les fréquences hebdomadaire et mensuelle...")

    all_weekly = aggregate_prices(all_prices, "W-FRI")
    with open(out_weekly, "wb") as f:
        pickle.dump(all_weekly, f)
    print(f"[SUCCESS] Fichier hebdomadaire sauvegardé → {out_weekly}")

    all_monthly = aggregate_prices(all_prices, "M")
    with open(out_monthly, "wb") as f:
        pickle.dump(all_monthly, f)
    print(f"[SUCCESS] Fichier mensuel sauvegardé → {out_monthly}")

    print("\n🎯 Terminé : Données agrégées générées avec succès.")
    return out_weekly, out_monthly


if __name__ == "__main__":
    run_aggregation()
