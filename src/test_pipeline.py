# =============================================================================
# SCRIPT DE TEST DU PIPELINE BRVM (DATA_MANAGER + COPULA)
# =============================================================================
# Objectif :
#   - Vérifier l’existence des fichiers de données traitées
#   - Lancer data_manager et copula si nécessaire
#   - Confirmer la génération correcte des sorties (logs, topK, indicateurs, copules)
#   - Afficher un résumé synthétique du statut du pipeline
# =============================================================================

import os
import subprocess
import time
from datetime import datetime

# -----------------------------------------------------------------------------
# CHEMINS
# -----------------------------------------------------------------------------
base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
processed_path = os.path.join(base_path, "processed_data")
logs_path = os.path.join(base_path, "logs")
outputs_path = os.path.join(base_path, "outputs")

required_data_files = [
    "all_data.pkl",
    "dividendes.pkl",
    "fundamentals_panel.pkl",
]

topk_files = [
    "topk_daily.pkl",
    "topk_weekly.pkl",
    "topk_monthly.pkl",
]

copula_outputs = [
    "copula_results_daily",
    "copula_results_weekly",
    "copula_results_monthly",
]

# -----------------------------------------------------------------------------
# 1️⃣ Vérification des données sources
# -----------------------------------------------------------------------------
print("\n=== 🔍 VÉRIFICATION DES FICHIERS DE DONNÉES ===")
missing = []
for f in required_data_files:
    fp = os.path.join(processed_path, f)
    if os.path.exists(fp):
        print(f"✅ {f}")
    else:
        print(f"❌ {f} manquant")
        missing.append(f)

if missing:
    print("\n⚠️ Certains fichiers manquent. Place-les dans processed_data avant de continuer.")
    exit(1)

# -----------------------------------------------------------------------------
# 2️⃣ Vérification de data_manager.py
# -----------------------------------------------------------------------------
print("\n=== ⚙️ EXÉCUTION DE DATA_MANAGER ===")
data_manager_log = os.path.join(logs_path, "data_manager_log.txt")
subprocess.run(["python", "-m", "src.data_manager"])
time.sleep(3)

# Vérification des sorties topk
print("\n=== 📦 VÉRIFICATION DES FICHIERS TOP-K ===")
missing_topk = []
for f in topk_files:
    fp = os.path.join(processed_path, f)
    if os.path.exists(fp):
        print(f"✅ {f}")
    else:
        print(f"❌ {f} non généré")
        missing_topk.append(f)

if missing_topk:
    print("\n⚠️ Data Manager n’a pas produit tous les fichiers attendus.")
else:
    print("\n✅ Tous les fichiers Top-K sont présents.")

# -----------------------------------------------------------------------------
# 3️⃣ Vérification de copula.py
# -----------------------------------------------------------------------------
print("\n=== 🧠 EXÉCUTION DU MODULE COPULA ===")
subprocess.run(["python", "-m", "src.copula"])
time.sleep(3)

# Vérification des résultats Copule
print("\n=== 📊 VÉRIFICATION DES RÉSULTATS COPULE ===")
found_copulas = []
for root, dirs, files in os.walk(outputs_path):
    for f in files:
        if any(tag in f for tag in copula_outputs) and f.endswith(".pkl"):
            found_copulas.append(f)

if found_copulas:
    print("✅ Fichiers Copule générés :")
    for f in sorted(found_copulas):
        print("   →", f)
else:
    print("❌ Aucun fichier Copule trouvé. Vérifie copula.py ou les fichiers TopK.")

# -----------------------------------------------------------------------------
# 4️⃣ Vérification des logs
# -----------------------------------------------------------------------------
print("\n=== 🧾 LOGS ===")
for f in ["data_manager_log.txt", "copula_log.txt", "topk_summary.txt"]:
    fp = os.path.join(logs_path, f)
    if os.path.exists(fp):
        print(f"✅ Log présent : {f}")
    else:
        print(f"⚠️ Log manquant : {f}")

# -----------------------------------------------------------------------------
# 5️⃣ Résumé global
# -----------------------------------------------------------------------------
print("\n=== ✅ RÉSUMÉ FINAL ===")
print(f"📅 Test effectué le {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"📂 processed_data : {len(os.listdir(processed_path))} fichiers")
print(f"📂 outputs : {len(os.listdir(outputs_path))} fichiers générés")
print(f"📂 logs : {len(os.listdir(logs_path))} fichiers de log\n")

print("🎯 Si tout est en vert (✅), ton pipeline BRVM est entièrement fonctionnel 🚀")
