import pickle, os, pandas as pd

for mode in ["daily", "weekly", "monthly"]:
    path = os.path.join("processed_data", f"topk_{mode}.pkl")
    if not os.path.exists(path):
        print(f"❌ Fichier manquant : {path}")
        continue

    with open(path, "rb") as f:
        data = pickle.load(f)

    print(f"\n=== {mode.upper()} ===")
    print("Nombre de dates :", len(data))
    if len(data) > 0:
        first_date = list(data.keys())[0]
        df = data[first_date]
        print("Exemple date :", first_date)
        print("Shape :", df.shape)
        print("Colonnes :", df.columns.tolist())
        print(df.head())
