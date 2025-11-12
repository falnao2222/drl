# =============================================================================
# SCRIPT DE PRÉ-TRAITEMENT DES DONNÉES BRVM
# =============================================================================
# Objectif :
#   Charger, nettoyer, synchroniser et sauvegarder les données de marché et fondamentales
#   pour la gestion dynamique de portefeuille (BRVM).
#
# Sorties :
#   processed_data/
#       ├── all_data.pkl
#       ├── nb_actions.pkl
#       ├── dividendes.pkl
#       ├── actions_secteurs_pays.pkl
#       ├── fundamentals_panel.pkl
#       ├── BRVMC.pkl
#   logs/
#       ├── preprocessing_log.txt
# =============================================================================

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime

print("🚀 Début du script de pré-traitement des données BRVM...")

# -----------------------------------------------------------------------------
# LOGGING AUTOMATIQUE DANS UN FICHIER
# -----------------------------------------------------------------------------
base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
log_dir = os.path.join(base_path, "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "preprocessing_log.txt")

class Tee:
    """Duplique les sorties stdout/stderr dans un fichier et le terminal."""
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

# Ouvre le fichier log avec horodatage
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
with open(log_file, "a", encoding="utf-8") as f:
    f.write(f"\n\n===== LANCEMENT DU SCRIPT ({timestamp}) =====\n")
    f.write("=============================================\n\n")

# Redirige stdout et stderr
log_stream = open(log_file, "a", encoding="utf-8")
sys.stdout = Tee(sys.stdout, log_stream)
sys.stderr = Tee(sys.stderr, log_stream)

# -----------------------------------------------------------------------------
# 1️⃣ CHEMINS
# -----------------------------------------------------------------------------
data_path = os.path.join(base_path, "data")
output_path = os.path.join(base_path, "processed_data")
os.makedirs(output_path, exist_ok=True)
print(f"📂 Données traitées sauvegardées dans : {os.path.abspath(output_path)}")

# -----------------------------------------------------------------------------
# 2️⃣ CHARGEMENT DES FICHIERS SOURCES
# -----------------------------------------------------------------------------
try:
    print("\n--- Chargement des fichiers Excel/CSV ---")
    cours_path = os.path.join(data_path, "all_datas.xlsx")
    dividendes_path = os.path.join(data_path, "dividendes.xlsx")
    nb_actions_path = os.path.join(data_path, "nb_actions.xlsx")
    actions_secteurs_pays_path = os.path.join(data_path, "actions_secteurs_pays.xlsx")
    indices_path = os.path.join(data_path, "brvm_indexes.csv")

    required_files = [cours_path, dividendes_path, nb_actions_path, actions_secteurs_pays_path, indices_path]
    for f in required_files:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Fichier manquant : {f}")

    xls = pd.ExcelFile(cours_path)
    dividendes_df = pd.read_excel(dividendes_path)
    nb_actions_df = pd.read_excel(nb_actions_path)
    actions_secteurs_pays_df = pd.read_excel(actions_secteurs_pays_path)
    indices_df = pd.read_csv(indices_path, parse_dates=["Date"])

    print("✅ Tous les fichiers sources chargés avec succès.")
except Exception as e:
    print(f"❌ ERREUR : Problème lors du chargement des fichiers : {e}")
    raise e

# -----------------------------------------------------------------------------
# 3️⃣ TRANSFORMATION DES DONNÉES DE PRIX
# -----------------------------------------------------------------------------
try:
    print("\n--- Transformation des données de prix ('all_data') ---")
    all_data_list = []
    for act in xls.sheet_names:
        df = xls.parse(act)
        df["Date"] = pd.to_datetime(df["Date"])
        df["Ticker"] = act
        all_data_list.append(df)

    all_data_df = pd.concat(all_data_list, ignore_index=True)
    all_data_df = all_data_df.set_index(["Date", "Ticker"]).sort_index().unstack(level="Ticker")
    all_data_df.columns = all_data_df.columns.swaplevel(0, 1)
    all_data_df = all_data_df.sort_index(axis=1, level=0)
    all_data_df.columns.names = ["Ticker", "Price"]

    list_actifs = list(all_data_df.columns.get_level_values("Ticker").unique())
    print(f"✅ 'all_data' transformé. Shape: {all_data_df.shape}")
    print(f"➡️ Nombre d’actifs détectés : {len(list_actifs)}")

except Exception as e:
    print(f"❌ ERREUR lors de la transformation des prix : {e}")
    raise e

# -----------------------------------------------------------------------------
# 4️⃣ SYNCHRONISATION DES DONNÉES FONDAMENTALES
# -----------------------------------------------------------------------------
try:
    print("\n--- Création et synchronisation des panels fondamentaux ---")

    nb_actions_df.rename(columns={"Symbol": "Ticker"}, inplace=True)
    dividendes_df.rename(columns={"Date": "Year"}, inplace=True)
    actions_secteurs_pays_df.rename(columns={"Symbol": "Ticker"}, inplace=True)

    nb_actions_df["Ticker"] = nb_actions_df["Ticker"].str.upper()
    actions_secteurs_pays_df["Ticker"] = actions_secteurs_pays_df["Ticker"].str.upper()

    nb_actions_df = nb_actions_df[nb_actions_df["Ticker"].isin(list_actifs)]
    actions_secteurs_pays_df = actions_secteurs_pays_df[
        actions_secteurs_pays_df["Ticker"].isin(list_actifs)
    ]

    nb_actions_df.set_index("Ticker", inplace=True)
    actions_secteurs_pays_df.set_index("Ticker", inplace=True)

    fundamentals = nb_actions_df.join(actions_secteurs_pays_df, how="left")
    if "Company name" in fundamentals.columns:
        fundamentals.drop(columns=["Company name"], inplace=True)

    fundamentals_onehot = pd.get_dummies(fundamentals, columns=["Sector", "Country"], dtype=float)

    dividendes_long = dividendes_df.melt(id_vars=["Year"], var_name="Ticker", value_name="Dividende")
    dividendes_long = dividendes_long[dividendes_long["Ticker"].isin(list_actifs)]
    dividendes_long.dropna(subset=["Year"], inplace=True)
    dividendes_long["Year"] = dividendes_long["Year"].astype(int)
    dividendes_pivot = dividendes_long.pivot_table(index="Ticker", columns="Year", values="Dividende")

    dates = all_data_df.index.get_level_values(0).unique()
    tickers = fundamentals.index
    panel_index = pd.MultiIndex.from_product([dates, tickers], names=["Date", "Ticker"])
    fundamentals_panel = pd.DataFrame(index=panel_index)

    for col in fundamentals_onehot.columns:
        col_map = fundamentals_onehot[col].to_dict()
        fundamentals_panel[col] = fundamentals_panel.index.get_level_values("Ticker").map(col_map).fillna(0)

    fundamentals_panel = fundamentals_panel.astype(float).reset_index()
    fundamentals_panel["Year_prev"] = fundamentals_panel["Date"].dt.year - 1

    def get_dividende_vectorized(df, pivot):
        pivot_stacked = pivot.stack().reset_index(name="dividende_last_year")
        df = pd.merge(df, pivot_stacked, left_on=["Ticker", "Year_prev"], right_on=["Ticker", "Year"], how="left")
        df["dividende_last_year"] = df["dividende_last_year"].fillna(0.0)
        return df.drop(columns=["Year"], errors="ignore")

    fundamentals_panel = get_dividende_vectorized(fundamentals_panel, dividendes_pivot)
    fundamentals_panel = fundamentals_panel.drop(columns=["Year_prev"], errors="ignore").set_index(["Date", "Ticker"])

    print(f"✅ Panel fondamental final synchronisé. Shape: {fundamentals_panel.shape}")

except Exception as e:
    print(f"❌ ERREUR lors de la création du panel fondamental : {e}")
    raise e

# -----------------------------------------------------------------------------
# 5️⃣ INTÉGRATION DE L'INDICE BRVM COMPOSITE
# -----------------------------------------------------------------------------
try:
    print("\n--- Intégration de l'indice BRVM Composite ---")
    indices_pivot = indices_df.pivot(index="Date", columns="Ticker", values=["Close", "High", "Low", "Open", "Volume"])
    indices_pivot.columns = indices_pivot.columns.set_names(["PriceType", "Ticker"])
    indices_pivot = indices_pivot.reorder_levels(["Ticker", "PriceType"], axis=1)
    indices_pivot = indices_pivot.sort_index(axis=1, level=0)

    indices_brvmc = indices_pivot["BRVMC"]
    indices_brvmc = indices_brvmc.stack(level=0).rename_axis(["Date", "Ticker"])

    with open(os.path.join(output_path, "BRVMC.pkl"), "wb") as f:
        pickle.dump(indices_brvmc, f)
    print("✅ Indice BRVM Composite sauvegardé ('BRVMC.pkl').")

except Exception as e:
    print(f"❌ ERREUR lors de l'intégration de l'indice : {e}")
    raise e

# -----------------------------------------------------------------------------
# 6️⃣ SAUVEGARDE DES DONNÉES TRAITÉES
# -----------------------------------------------------------------------------
try:
    print("\n--- Sauvegarde des DataFrames traités ---")
    data_to_save = {
        "all_data.pkl": all_data_df,
        "nb_actions.pkl": nb_actions_df,
        "dividendes.pkl": dividendes_df,
        "actions_secteurs_pays.pkl": actions_secteurs_pays_df,
        "fundamentals_panel.pkl": fundamentals_panel,
    }

    for fname, df_to_save in data_to_save.items():
        file_path = os.path.join(output_path, fname)
        with open(file_path, "wb") as f:
            pickle.dump(df_to_save, f)
        size_mb = os.path.getsize(file_path) / 1e6
        print(f"  -> '{fname}' sauvegardé ({df_to_save.shape}) [{size_mb:.2f} Mo].")

    print("\n✅✅✅ PRÉ-TRAITEMENT TERMINÉ AVEC SUCCÈS ✅✅✅")

except Exception as e:
    print(f"❌ ERREUR lors de la sauvegarde : {e}")
    raise e

# -----------------------------------------------------------------------------
# 7️⃣ VALIDATION FINALE
# -----------------------------------------------------------------------------
try:
    print("\n--- Validation de la cohérence ---")
    tickers_final = fundamentals_panel.index.get_level_values("Ticker").unique()
    tickers_perdus = set(list_actifs) - set(tickers_final)
    print(f"✅ Nombre final d'actifs synchronisés : {len(tickers_final)}")
    if len(tickers_perdus) > 0:
        print(f"⚠️ Tickers manquants après synchronisation : {tickers_perdus}")
    else:
        print("💯 Tous les tickers du fichier all_data sont bien synchronisés.")
except Exception as e:
    print(f"❌ Erreur lors de la validation finale : {e}")
