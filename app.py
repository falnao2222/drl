import os

import pandas as pd
import streamlit as st


def load_metrics(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.warning("Fichier de métriques introuvable.")
        return pd.DataFrame()
    return pd.read_csv(path)


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def best_models(df: pd.DataFrame) -> pd.DataFrame:
    metrics = {
        "total_return": "max",
        "annualized_return": "max",
        "volatility": "min",
        "sharpe": "max",
        "sortino": "max",
        "max_drawdown": "min",
        "cvar_95": "min",
        "turnover": "min",
    }
    rows = []
    for metric, agg in metrics.items():
        if metric not in df.columns:
            continue
        idx = df[metric].idxmax() if agg == "max" else df[metric].idxmin()
        rows.append(
            {
                "metric": metric,
                "variant": df.loc[idx, "variant"],
                "mode": df.loc[idx, "mode"],
                "value": df.loc[idx, metric],
            }
        )
    return pd.DataFrame(rows)


def equity_chart(run_base: str, variant: str, mode: str):
    path = os.path.join(run_base, variant, mode, "equity_curve.csv")
    df = load_csv(path)
    if df.empty:
        st.info("Courbe d'équité non disponible.")
        return
    df["date"] = pd.to_datetime(df["date"])
    st.line_chart(df.set_index("date")["equity"], height=250)


def allocation_chart(run_base: str, variant: str, mode: str):
    path = os.path.join(run_base, variant, mode, "weights_history.csv")
    df = load_csv(path)
    if df.empty:
        st.info("Historique d'allocations indisponible.")
        return
    df["date"] = pd.to_datetime(df["date"])
    pivot = df.pivot_table(index="date", columns="ticker", values="weight", aggfunc="first").fillna(0.0)
    st.area_chart(pivot, height=250)


def turnover_chart(run_base: str, variant: str, mode: str):
    path = os.path.join(run_base, variant, mode, "turnover.csv")
    df = load_csv(path)
    if df.empty:
        return
    df["date"] = pd.to_datetime(df["date"])
    st.bar_chart(df.set_index("date")["turnover"], height=200)


def comparison_bar(df: pd.DataFrame, metric: str):
    if metric not in df.columns:
        st.warning(f"Métrique {metric} absente.")
        return
    chart_df = df.pivot_table(index="mode", columns="variant", values=metric)
    st.bar_chart(chart_df)


def main():
    st.set_page_config(page_title="BRVM RL Dashboard", layout="wide")
    st.title("Comparaison des stratégies – BRVM RL")
    metrics_path = st.sidebar.text_input("Chemin du fichier de métriques", "outputs/metrics/summary.csv")
    run_base = st.sidebar.text_input("Dossier runs", "outputs/runs")
    df = load_metrics(metrics_path)
    if df.empty:
        return

    st.subheader("Tableau comparatif")
    st.dataframe(df)

    st.subheader("Meilleur modèle par métrique")
    st.table(best_models(df))

    variant = st.selectbox("Variant / Modèle", sorted(df["variant"].unique()))
    mode = st.selectbox("Fréquence de rééquilibrage", sorted(df["mode"].unique()))
    subset = df[(df["variant"] == variant) & (df["mode"] == mode)]
    st.write("Métriques détaillées", subset.T)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Évolution du portefeuille")
        equity_chart(run_base, variant, mode)
        st.markdown("#### Turnover")
        turnover_chart(run_base, variant, mode)
    with col2:
        st.markdown("#### Allocations dynamiques")
        allocation_chart(run_base, variant, mode)

    st.subheader("Comparaison par fréquence")
    metric_choice = st.selectbox(
        "Métrique à comparer",
        ["total_return", "annualized_return", "volatility", "sharpe", "sortino", "max_drawdown", "cvar_95", "turnover"],
    )
    comparison_bar(df, metric_choice)


if __name__ == "__main__":
    main()
