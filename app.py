import os

import pandas as pd
import streamlit as st


def load_metrics(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.warning("Fichier de métriques introuvable.")
        return pd.DataFrame()
    return pd.read_csv(path)


def main():
    st.set_page_config(page_title="BRVM RL Dashboard", layout="wide")
    st.title("Comparaison des stratégies – BRVM RL")
    metrics_path = st.sidebar.text_input("Chemin du fichier de métriques", "outputs/metrics/summary.csv")
    df = load_metrics(metrics_path)
    if df.empty:
        return
    st.subheader("Tableau comparatif")
    st.dataframe(df)
    variant = st.selectbox("Variant", sorted(df["variant"].unique()))
    mode = st.selectbox("Mode de rééquilibrage", sorted(df["mode"].unique()))
    subset = df[(df["variant"] == variant) & (df["mode"] == mode)]
    st.write("Métriques détaillées", subset.T)


if __name__ == "__main__":
    main()
