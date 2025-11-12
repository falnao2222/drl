"""
===========================================================
GÉNÉRATION DES DONNÉES AGRÉGÉES (WEEKLY / MONTHLY)
Projet : BRVM Dynamic Portfolio Management
===========================================================

Ce script convertit les données de prix journalières
(all_data.pkl) en versions hebdomadaires et mensuelles
compatibles avec les modèles Copula et GARCH multi-fréquences.
"""

import os
import pickle
import pandas as pd
from tqdm import tqdm

# ==========================================================
# === CHEMINS DE BASE =====================================
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../processed_data")

path_daily = os.path.join(DATA_DIR, "all_data.pkl")
out_weekly = os.path.join(DATA_DIR, "all_data_weekly.pkl")
out_monthly = os.path.join(DATA_DIR, "all_data_monthly.pkl")

os.makedirs(DATA_DIR, exist_ok=True)

# ==========================================================
# === AGRÉGATION DES DONNÉES ===============================
# ==========================================================
def aggregate_prices(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Agrège un DataFrame multi-colonnes (Ticker, Variable)
    à une fréquence donnée ('W-FRI' ou 'M').
    """
    agg_map = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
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

            # Appliquer la méthode adaptée
            method = agg_map[var_lower]
            resampled = getattr(series.resample(freq), method)()

            # Remplir les trous si le marché ne cote pas chaque semaine
            resampled = resampled.ffill()

            aggregated[col] = resampled
        except Exception as e:
            print(f"[WARN] Échec agrégation pour {col}: {e}")

    out_df = pd.DataFrame(aggregated).dropna(how="all")
    print(f"[INFO] {freq} : {out_df.shape[0]} périodes x {out_df.shape[1]} colonnes")
    return out_df


# ==========================================================
# === MAIN =================================================
# ==========================================================
if __name__ == "__main__":
    print("\n===== AGRÉGATION DES DONNÉES BRVM =====")

    if not os.path.exists(path_daily):
        raise FileNotFoundError(f"Fichier introuvable : {path_daily}")

    with open(path_daily, "rb") as f:
        all_prices = pickle.load(f)

    print(f"[INFO] Données journalières chargées : {all_prices.shape[0]} lignes x {all_prices.shape[1]} colonnes")
    print("[INFO] Conversion vers les fréquences hebdomadaire et mensuelle...")

    # --- Hebdomadaire (dernier vendredi) ---
    all_weekly = aggregate_prices(all_prices, "W-FRI")
    with open(out_weekly, "wb") as f:
        pickle.dump(all_weekly, f)
    print(f"[SUCCESS] Fichier hebdomadaire sauvegardé → {out_weekly}")

    # --- Mensuelle (fin de mois) ---
    all_monthly = aggregate_prices(all_prices, "M")
    with open(out_monthly, "wb") as f:
        pickle.dump(all_monthly, f)
    print(f"[SUCCESS] Fichier mensuel sauvegardé → {out_monthly}")

    print("\n🎯 Terminé : Données agrégées générées avec succès.")
