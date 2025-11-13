# =============================================================================
# BRVM Dynamic Portfolio Management — Copula Modeling Module
# Author : Naofal
# Thesis : Gestion dynamique de portefeuille basée sur les copules et le Reinforcement Learning (SAC)
# Date : Novembre 2025
# =============================================================================

import os
import warnings
import pickle
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as st
from tqdm import tqdm
from datetime import datetime
from arch import arch_model
from pyvinecopulib import Vinecop, FitControlsVinecop
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox, normal_ad
from sklearn.neighbors import KernelDensity
import traceback
import networkx as nx
from pyvinecopulib import BicopFamily
from joblib import Parallel, delayed

# Importer la configuration générale
from src.config import get_config
# === STYLE GLOBAL DES FIGURES ===
plt.style.use("seaborn-v0_8")
plt.rcParams.update({
    "axes.facecolor": "#F9FAFB",
    "grid.color": "#D3D3D3",
    "axes.labelcolor": "#2C3E50",
    "text.color": "#2C3E50",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})


warnings.filterwarnings("ignore")


def sanitize_name(name) -> str:
    """Convertit un identifiant (ticker, tuple MultiIndex) en nom de fichier sûr."""
    text = str(name)
    text = text.replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", text)

# ==========================================================
# === CHARGEMENT DYNAMIQUE DE LA CONFIGURATION ============
# ==========================================================
def load_mode_config(mode: str):
    """
    Charge dynamiquement la configuration pour la période donnée (daily, weekly, monthly).
    Crée automatiquement les dossiers de sortie et de logs si nécessaires.
    """
    config = get_config(mode)
    cop_cfg = config.copula

    os.makedirs(cop_cfg.copula_log_dir, exist_ok=True)
    os.makedirs(cop_cfg.copula_output_dir, exist_ok=True)
    os.makedirs(config.data.processed_path, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"📅 Mode : {mode.upper()}")
    print(f"🧩 Fenêtre : {cop_cfg.window_size}")
    print(f"📊 Types GARCH testés : {cop_cfg.garch_types}")
    print(f"🌐 Familles Copule : {cop_cfg.copula_families}")
    print("=" * 60 + "\n")
    return config, cop_cfg


# ==========================================================
# === LOGGING ==============================================
# ==========================================================
def log_debug(period, date, level, message, asset=None, exc=None,
              log_dir=None, debug=False):
    """
    Écrit un message de log clair et formaté dans les fichiers de logs dédiés.
    period : str (daily, weekly, monthly)
    date : datetime
    level : str (INFO, WARN, ERROR, SUCCESS)
    message : str
    asset : str (optionnel, nom de l’actif)
    exc : Exception (optionnel, pour loguer une exception)
    debug : bool (si True, affiche aussi dans la console)
    """
    time_str = datetime.now().strftime("%H:%M:%S")
    base = f"[{time_str}] [{level}] [{period.upper()}]"
    if asset:
        base += f" [{asset}]"
    msg = f"{base} {message}"

    if log_dir is None:
        log_dir = "logs"

    log_path = os.path.join(log_dir, f"{period}_{date.strftime('%Y%m%d')}.txt")
    master_path = os.path.join(log_dir, "copula_master.log")

    for path in [log_path, master_path]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
            if exc:
                f.write(traceback.format_exc() + "\n")

    if debug:
        print(msg)
        if exc:
            print(traceback.format_exc())


# ==========================================================
# === SÉLECTION AUTOMATIQUE DU MEILLEUR ARMA–GARCH =========
# ==========================================================
def select_best_garch_model(returns: pd.Series, cfg, period: str, date: datetime,
                            asset: str, log_dir: str, debug=False):
    """
    Teste plusieurs modèles ARMA–GARCH de types et ordres différents (p, q),
    et sélectionne le meilleur selon le critère BIC.
    returns : pd.Series des rendements bruts
    period : str (daily, weekly, monthly)
    date : datetime
    asset : str (nom de l’actif)
    debug : bool (si True, affiche aussi dans la console)
    """
    best_model, best_resid, best_params = None, None, (0, 0)
    best_type = None
    best_bic = np.inf

    # Nettoyage des rendements
    returns = np.asarray(returns)
    returns = returns[np.isfinite(returns)]
    if len(returns) < cfg.min_obs_for_garch or np.isclose(np.std(returns), 0):
        log_debug(period, date, "WARN",
                  "Série trop courte ou variance nulle", asset, log_dir=log_dir, debug=debug)
        return None, None, (0, 0), None, np.inf

    # Parcourir tous les types de modèles et ordres (p,q)
    for garch_type in cfg.garch_types:
        for p in range(1, cfg.garch_max_p + 1):
            for q in range(1, cfg.garch_max_q + 1):
                try:
                    model = arch_model(
                        returns,
                        mean='ARX',   # inclut ARMA(p)
                        lags=p,
                        vol=garch_type,
                        p=p,
                        q=q,
                        dist='t'      # distribution Student t
                    )
                    res = model.fit(disp="off")
                    bic = res.bic

                    if np.isfinite(bic) and bic < best_bic:
                        best_model = res
                        best_type = garch_type
                        best_params = (p, q)
                        best_resid = res.resid / res.conditional_volatility
                        best_bic = bic
                        log_debug(period, date, "INFO",
                                  f"{garch_type}({p},{q}) convergé | BIC={bic:.3f}",
                                  asset, log_dir=log_dir, debug=debug)
                except Exception as e:
                    log_debug(period, date, "ERROR",
                              f"Échec {garch_type}({p},{q})", asset, e,
                              log_dir=log_dir, debug=debug)

    if best_model is None:
        log_debug(period, date, "WARN",
                  "Aucun modèle ARMA–GARCH valide trouvé", asset, log_dir=log_dir, debug=debug)
    else:
        log_debug(period, date, "SUCCESS",
                  f"Modèle retenu : {best_type}({best_params[0]},{best_params[1]}) | BIC={best_bic:.3f}",
                  asset, log_dir=log_dir, debug=debug)

    return best_model, best_resid, best_params, best_type, best_bic
# ==========================================================
# === SIMULATION DES RENDEMENTS GARCH + EVT + KERNEL ======
# ==========================================================
def simulate_from_garch(model, n=1000, debug=False):
    """
    Simule des rendements bruts à partir d’un modèle GARCH déjà ajusté.
    Si la simulation échoue (trop peu de points valides), réessaye avec moins
    de pas pour éviter de bloquer le pipeline.
    """
    n = max(50, int(n))
    attempts = []
    for ratio in [1.0, 0.75, 0.5, 0.25]:
        candidate = max(50, int(n * ratio))
        if candidate not in attempts:
            attempts.append(candidate)

    last_error = None
    for n_obs in attempts:
        if not topk:
            log_debug(mode, date, "WARN", "Top-K vide pour cette date",
                      log_dir=log_dir, debug=cfg.debug_mode)
            continue

        try:
            sim = model.model.simulate(model.params, nobs=n_obs)
            data_sim = np.array(sim["data"], dtype=float)
            vol_sim = np.array(sim["volatility"], dtype=float)

            mask = np.isfinite(data_sim) & np.isfinite(vol_sim) & (vol_sim > 0)
            data_sim = data_sim[mask]
            vol_sim = vol_sim[mask]

            if len(data_sim) < 10:
                raise ValueError("Trop peu de données simulées valides.")

            resid_std = data_sim / vol_sim
            resid_std = resid_std[np.isfinite(resid_std)]

            if debug:
                print(
                    f"[GARCH Sim] {len(data_sim)} pts générés (nobs={n_obs}) — "
                    f"μ={np.mean(data_sim):.6f}, σ={np.std(data_sim):.6f}"
                )
            return resid_std, data_sim
        except Exception as err:
            last_error = err
            if debug:
                print(f"[WARN] Simulation GARCH échouée (nobs={n_obs}) : {err}")
            continue

    raise RuntimeError(f"Échec simulation GARCH après tentatives : {last_error}")



def augment_with_evt(data, cfg, debug=False):
    """
    Étend une série de résidus par KDE + EVT pour capturer correctement les queues.
    Retourne un échantillon enrichi conservant la moyenne/variance initiales.
    """
    try:
        data = np.array(data, dtype=float)
        data = data[np.isfinite(data)]
        if len(data) < 10:
            return data, []

        threshold = cfg.evt_threshold
        u = np.quantile(data, threshold)

        # === 1. Densité par noyau (KDE)
        kde = KernelDensity(kernel="gaussian", bandwidth=0.2).fit(data.reshape(-1, 1))
        kde_samples = np.exp(kde.score_samples(data.reshape(-1, 1)))

        # === 2. Modélisation des queues (Extreme Value Theory)
        upper = data[data > u]
        lower = data[data < -u]
        tail_up, tail_low = [], []

        if len(upper) > 5:
            tail_up = st.genpareto.rvs(*st.genpareto.fit(upper - u),
                                       size=cfg.num_scenarios)
        if len(lower) > 5:
            tail_low = -st.genpareto.rvs(*st.genpareto.fit(-lower - u),
                                         size=cfg.num_scenarios)

        # === 3. Fusion et re-scaling sur l’échelle initiale
        mix = np.concatenate([data, tail_low, tail_up])
        mix = (mix - np.mean(mix)) / np.std(mix)
        mix = mix * np.std(data) + np.mean(data)

        if debug:
            print(f"[EVT Mix] {len(data)} init + {len(tail_low)} low + {len(tail_up)} up "
                  f"→ total {len(mix)} échantillons, μ={np.mean(mix):.6f}, σ={np.std(mix):.6f}")

        return mix, kde_samples

    except Exception as e:
        if debug:
            print(f"Erreur mixture EVT: {e}")
        return data, []


def build_empirical_transform(samples: np.ndarray) -> dict:
    """
    Construit un transformateur empirique (CDF / inverse) à partir d'un échantillon.

    Args:
        samples: Résidus standardisés (potentiellement étendus par EVT/KDE).

    Returns:
        dict contenant les points triés et leur CDF associée.
    """
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if len(samples) < 5:
        raise ValueError("Échantillon trop court pour construire la CDF empirique.")

    sorted_vals = np.sort(samples)
    cdf_vals = np.linspace(1.0 / (len(sorted_vals) + 1), len(sorted_vals) / (len(sorted_vals) + 1), len(sorted_vals))
    return {"sorted": sorted_vals, "cdf": cdf_vals}


def residuals_to_uniform(residuals: np.ndarray, transform: dict) -> np.ndarray:
    """Projette des résidus sur [0,1] via la CDF empirique."""
    return np.interp(
        residuals,
        transform["sorted"],
        transform["cdf"],
        left=1e-6,
        right=1 - 1e-6,
    )


def uniform_to_residual(u: np.ndarray, transform: dict) -> np.ndarray:
    """Projette des pseudo-observations U(0,1) vers l'espace des résidus."""
    return np.interp(
        u,
        transform["cdf"],
        transform["sorted"],
        left=transform["sorted"][0],
        right=transform["sorted"][-1],
    )

# ==========================================================
# === AJUSTEMENT ET VISUALISATION R-VINE COPULE ============
# ==========================================================
def fit_vine_copula(df, date, period, cfg, log_dir, debug=False):
    """
    Ajuste une copule R-Vine sur les résidus standardisés simulés.
    Sauvegarde le modèle, les matrices τ, et les visualisations.
    """
    valid_df = df.dropna(axis=1)
    if valid_df.shape[1] < 3:
        log_debug(period, date, "WARN", "Moins de 3 actifs valides pour la copule",
                  log_dir=log_dir, debug=debug)
        return None

    try:
        # === Transformation en pseudo-observations U[0,1] ===
        u = valid_df.rank(axis=0) / (len(valid_df) + 1)
        d = u.shape[1]
        log_debug(period, date, "INFO", f"Fitting R-Vine ({d} actifs) ...",
                  log_dir=log_dir, debug=debug)

        # Conversion des noms de familles (strings) en objets BicopFamily
        FAMILY_MAP = {
            "gaussian": BicopFamily.gaussian,
            "student": BicopFamily.student,
            "clayton": BicopFamily.clayton,
            "gumbel": BicopFamily.gumbel,
            "frank": BicopFamily.frank,
            "joe": BicopFamily.joe,
            "bb1": BicopFamily.bb1,
            "bb6": BicopFamily.bb6,
            "bb7": BicopFamily.bb7,
            "bb8": BicopFamily.bb8,
            "indep": BicopFamily.indep,
        }

        valid_families = [FAMILY_MAP[f] for f in cfg.copula_families if f in FAMILY_MAP]

        controls = FitControlsVinecop(
            family_set=valid_families,
            parametric_method="itau",
            nonparametric_method="constant",
            selection_criterion=cfg.copula_selection_criterion,
            tree_criterion=cfg.copula_tree_criterion,
            preselect_families=True,
            num_threads=cfg.num_threads
        )

        # === Ajustement du modèle ===
        cop = Vinecop.from_data(u.values, controls=controls)
        log_debug(period, date, "SUCCESS", "Copule R-Vine ajustée avec succès",
                  log_dir=log_dir, debug=debug)

        # === 🔥 Extraction et sauvegarde des familles dans cop._families ===
        try:
            cop._families = []
            for t, tree in enumerate(cop.get_tree_structures()):
                fams_t = []
                for (i, j) in tree.get_edges():
                    try:
                        fam = cop.get_pair_copula(t, i, j).family_name
                    except Exception:
                        fam = "unknown"
                    fams_t.append({"pair": (i, j), "family": fam})
                cop._families.append(fams_t)
            if debug:
                print(f"✅ Familles enregistrées ({len(cop._families)} niveaux)")
        except Exception as e:
            if debug:
                print(f"⚠️ Impossible d’extraire les familles : {e}")

        # === Sauvegarde du modèle ===
        os.makedirs(cfg.copula_output_dir, exist_ok=True)
        model_path = os.path.join(cfg.copula_output_dir, f"copula_{period}_{date.strftime('%Y%m%d')}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(cop, f)
        log_debug(period, date, "INFO", f"Modèle sauvegardé : {model_path}",
                  log_dir=log_dir, debug=debug)

        # === Matrice des τ de Kendall ===
        if hasattr(cop, "get_tau_matrix"):
            tau_mat = cop.get_tau_matrix()
        else:
            tau_mat = np.corrcoef(u.values, rowvar=False)

        tickers = [str(c) for c in valid_df.columns]
        tau_df = pd.DataFrame(tau_mat, index=tickers, columns=tickers)
        tau_path = os.path.join(cfg.copula_output_dir, f"tau_matrix_{period}_{date.strftime('%Y%m%d')}.csv")
        tau_df.to_csv(tau_path)
        log_debug(period, date, "INFO", f"Matrice τ sauvegardée : {tau_path}",
                  log_dir=log_dir, debug=debug)

        # === Visualisation graphique ===
        visualize_vine_structure(cop, tickers, tau_mat, date, period, cfg, debug)
        return cop

    except Exception as e:
        log_debug(period, date, "ERROR", "Erreur lors de l’ajustement de la copule",
                  exc=e, log_dir=log_dir, debug=debug)
        return None



# ==========================================================
# === VISUALISATION STRUCTURE R-VINE AVEC FAMILLES ========
# ==========================================================
def visualize_vine_structure(cop, tickers, tau_mat, date, period, cfg, debug=False):
    """
    Visualisation R-Vine pro avec récupération fiable des familles
    (utilise cop._families si disponible).
    """
    import matplotlib.patheffects as pe

    try:
        os.makedirs(cfg.copula_output_dir, exist_ok=True)
        G = nx.Graph()
        n = len(tickers)
        for i in range(n):
            G.add_node(i, label=tickers[i])

        # === Étape 1 : récupération robuste des familles ===
        pair_families = {}

        # 🔹 Lecture directe depuis cop._families
        if hasattr(cop, "_families") and cop._families:
            for level in cop._families:
                for item in level:
                    i, j = item["pair"]
                    fam = item["family"]
                    pair_families[(i, j)] = fam
            if debug:
                print(f"✅ Familles récupérées depuis cop._families ({len(pair_families)})")

        # 🔹 Fallback si vide
        if not pair_families:
            try:
                for t in range(len(cop.get_tree_structures())):
                    tree = cop.get_tree_structures()[t]
                    for (i, j) in tree.get_edges():
                        fam = cop.get_pair_copula(t, i, j).family_name
                        pair_families[(i, j)] = fam
            except Exception as e:
                if debug:
                    print(f"⚠️ Pas de familles détectées : {e}")

        # === Étape 2 : Construction du graphe ===
        for i in range(n):
            for j in range(i + 1, n):
                tau = abs(tau_mat[i, j])
                fam = pair_families.get((i, j), pair_families.get((j, i), "?"))
                G.add_edge(i, j, weight=tau, raw_tau=tau_mat[i, j], family=fam)

        # === Étape 3 : Visualisation ===
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(12, 8))
        pos = nx.spring_layout(G, k=0.8, seed=42)

        centrality = nx.degree_centrality(G)
        node_colors = [centrality[i] for i in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, cmap="Blues",
                               node_size=1300, edgecolors="black", ax=ax)
        nx.draw_networkx_labels(G, pos, {i: tickers[i] for i in range(n)},
                                font_size=9, font_weight="bold", ax=ax)

        edges = list(G.edges(data=True))
        if not edges:
            log_debug(period, date, "WARN", "Aucune arête détectée dans le graphe R-Vine",
                      log_dir=cfg.copula_log_dir, debug=debug)
            return None

        weights = [d["weight"] for (_, _, d) in edges] or [0.0]
        max_weight = max(weights) if weights else 1.0
        normalized_weights = [max(0.1, (w / max_weight) if max_weight > 0 else 0.1) for w in weights]
        nx.draw_networkx_edges(
            G,
            pos,
            width=[1.5 + 3 * w for w in weights],
            edge_color=weights,
            edge_cmap=plt.cm.RdYlGn,
            ax=ax,
            alpha=0.85,
        )

        for ((u, v, d), norm_w) in zip(edges, normalized_weights):
            fam = d.get("family", "?")
            x = (pos[u][0] + pos[v][0]) / 2
            y = (pos[u][1] + pos[v][1]) / 2
            ax.text(x, y, fam,
                    fontsize=8,
                    color="black",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.4 + 0.4 * norm_w),
                    path_effects=[pe.withStroke(linewidth=1.2, foreground="white")])

        sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn)
        sm.set_array(weights)
        cbar = fig.colorbar(sm, ax=ax, label="|τ de Kendall|", shrink=0.8)
        cbar.ax.tick_params(labelsize=8)

        ax.set_title(f"Structure R-Vine ({period.upper()}) – {date.strftime('%Y-%m-%d')}",
                     fontsize=13, fontweight="bold", pad=15)
        ax.axis("off")
        plt.tight_layout()

        fig_path = os.path.join(cfg.copula_output_dir,
                                f"vine_graph_{period}_{date.strftime('%Y%m%d')}.png")
        plt.savefig(fig_path, dpi=400, bbox_inches="tight", facecolor="white")
        plt.close()

        log_debug(period, date, "SUCCESS",
                  f"Graphe R-Vine avec familles sauvegardé : {fig_path}",
                  log_dir=cfg.copula_log_dir, debug=debug)
        return fig_path

    except Exception as e:
        log_debug(period, date, "ERROR", "Erreur visualisation R-Vine (familles)",
                  exc=e, log_dir=cfg.copula_log_dir, debug=debug)
        if debug:
            print(f"Erreur visualisation : {e}")
        return None



# ==========================================================
# === PIPELINE PRINCIPAL MULTI-FRÉQUENCE ===================
# ==========================================================
from joblib import Parallel, delayed

# ==========================================================
# === PIPELINE PRINCIPAL MULTI-FRÉQUENCE (PARALLÈLE) ======
# ==========================================================
def process_period(mode: str):
    """
    Pipeline copule complet pour une fréquence donnée :
        1. Chargement des top-k DataFrame
        2. Ajustement ARMA-GARCH + estimation des marges (résidus → U)
        3. Ajustement R-Vine sur les résidus uniformisés
        4. Diagnostics + visualisations + simulations
    """
    config, cfg = load_mode_config(mode)
    data_dir = config.data.processed_path
    log_dir = cfg.copula_log_dir

    path_topk = os.path.join(data_dir, f"topk_{mode}.pkl")
    path_all = os.path.join(data_dir, cfg.file_map.get(mode, "all_data.pkl"))

    if not (os.path.exists(path_topk) and os.path.exists(path_all)):
        print(f"❌ Données manquantes pour {mode}.")
        return

    with open(path_topk, "rb") as f:
        topk_df = pickle.load(f)
    if isinstance(topk_df, dict):
        topk_series = pd.Series(topk_df)
    else:
        topk_df = pd.DataFrame(topk_df)
        if "Mode" in topk_df.columns:
            topk_df["Mode"] = topk_df["Mode"].astype(str).str.lower()
            topk_df = topk_df[topk_df["Mode"] == mode.lower()]
        topk_df["Date"] = pd.to_datetime(topk_df["Date"])

        def _merge_lists(values):
            merged = []
            for val in values:
                if isinstance(val, (list, tuple, set)):
                    merged.extend(list(val))
                else:
                    merged.append(val)
            return sorted(set(merged))

        topk_series = topk_df.groupby("Date")["Tickers"].apply(_merge_lists)

    topk_series = topk_series.sort_index()

    with open(path_all, "rb") as f:
        all_prices = pickle.load(f)
    all_results = {}
    window = cfg.windows[mode]

    for date, topk in tqdm(topk_series.items(), desc=f"Copula {mode.upper()}"):
        try:
            log_debug(
                mode, date, "INFO",
                f"🗓️ Traitement de {len(topk)} tickers pour {pd.Timestamp(date).date()}",
                log_dir=log_dir, debug=cfg.debug_mode
            )

            tickers = [
                c for c in all_prices.columns
                if isinstance(c, tuple) and c[0] in topk and c[1] == "Close"
            ]
            if len(tickers) < 3:
                log_debug(mode, date, "WARN", "Moins de 3 tickers valides – ignoré",
                          log_dir=log_dir, debug=cfg.debug_mode)
                continue

            idx = all_prices.index.get_indexer([pd.Timestamp(date)], method="ffill")
            if idx[0] == -1:
                continue

            sub = all_prices.iloc[max(0, idx[0] - window):idx[0]][tickers].dropna()
            if sub.empty:
                log_debug(mode, date, "WARN", "Sous-échantillon vide",
                          log_dir=log_dir, debug=cfg.debug_mode)
                continue

            rets = sub.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
            if rets.empty:
                log_debug(mode, date, "WARN", "Rendements vides après nettoyage",
                          log_dir=log_dir, debug=cfg.debug_mode)
                continue

            def process_single_asset(col):
                """Gère tout le pipeline GARCH + marges pour un actif."""
                asset_name = str(col)
                try:
                    r = rets[col].dropna()
                    if len(r) < 30 or np.isclose(r.std(), 0):
                        log_debug(mode, date, "WARN", "Série ignorée (trop courte/plate)",
                                  asset_name, log_dir=log_dir, debug=cfg.debug_mode)
                        return None

                    model, resid, _, _, _ = select_best_garch_model(
                        r, cfg, mode, date, asset_name, log_dir, debug=cfg.debug_mode
                    )
                    if model is None:
                        return None

                    resid = pd.Series(resid).replace([np.inf, -np.inf], np.nan).dropna()
                    resid_values = resid.values.astype(float)

                    resid_aug, _ = augment_with_evt(resid_values, cfg, debug=cfg.debug_mode)
                    transform = build_empirical_transform(resid_aug)

                    try:
                        resid_sim, rets_sim = simulate_from_garch(
                            model, n=cfg.num_scenarios, debug=cfg.debug_mode
                        )
                    except RuntimeError as sim_err:
                        log_debug(
                            mode,
                            date,
                            "WARN",
                            f"Simulation impossible pour {asset_name} : {sim_err}",
                            asset_name,
                            log_dir=log_dir,
                            debug=cfg.debug_mode,
                        )
                        return None
                    resid_sim_aug, _ = augment_with_evt(resid_sim, cfg, debug=cfg.debug_mode)
                    simulated_returns = resid_sim * np.std(r)

                    diagnose_garch_outputs(
                        asset_name, r.values, resid_values, resid_sim_aug,
                        simulated_returns, date, mode, cfg, log_dir
                    )
                    plot_real_vs_simulated(
                        r.values, resid_values, resid_sim_aug,
                        simulated_returns, asset_name, date, mode, cfg
                    )

                    return {
                        "asset": asset_name,
                        "residuals": resid_values,
                        "transform": transform,
                        "returns": r.values,
                    }
                except Exception as exc:
                    log_debug(mode, date, "ERROR", f"Erreur sur actif {asset_name}",
                              exc=exc, log_dir=log_dir, debug=cfg.debug_mode)
                    return None

            asset_payloads = Parallel(n_jobs=-1, backend="loky")(
                delayed(process_single_asset)(col) for col in rets.columns
            )
            asset_payloads = [p for p in asset_payloads if p]

            if len(asset_payloads) < 3:
                log_debug(mode, date, "WARN", "Moins de 3 séries valides après traitement",
                          log_dir=log_dir, debug=cfg.debug_mode)
                continue

            min_len = min(len(p["residuals"]) for p in asset_payloads)
            trimmed_residuals = {
                p["asset"]: p["residuals"][-min_len:] for p in asset_payloads
            }

            residual_df = pd.DataFrame(trimmed_residuals)
            copula = fit_vine_copula(residual_df, date, mode, cfg, log_dir, debug=cfg.debug_mode)
            if copula is None:
                continue

            u_df = residual_df.rank(axis=0) / (len(residual_df) + 1)
            compute_dependence_diagnostics(u_df, list(trimmed_residuals.keys()), date, mode, cfg)

            u_sim = pd.DataFrame(
                copula.simulate(cfg.num_scenarios),
                columns=list(trimmed_residuals.keys())
            )
            for payload in asset_payloads:
                asset = payload["asset"]
                transform = payload["transform"]
                sim_residuals = uniform_to_residual(u_sim[asset].values, transform)
                sim_returns = sim_residuals * np.std(payload["returns"])
                plot_density_comparison(
                    payload["returns"], sim_returns, asset, date, mode, cfg
                )

            all_results[date] = {
                "copula": copula,
                "residuals": residual_df,
            }

        except Exception as exc:
            log_debug(mode, date, "FATAL", "Erreur critique dans process_period",
                      exc=exc, log_dir=log_dir, debug=cfg.debug_mode)

    out_file = os.path.join(data_dir, f"copulas_{mode}.pkl")
    with open(out_file, "wb") as f:
        pickle.dump(all_results, f)

    log_debug(
        mode, datetime.now(), "SUCCESS",
        f"Copules {mode.upper()} terminées ({len(all_results)} dates traitées)",
        log_dir=log_dir, debug=cfg.debug_mode
    )

# ==========================================================
# === DIAGNOSTIC DES SORTIES GARCH / EVT ===================
# ==========================================================
def diagnose_garch_outputs(asset, rets, resid, resid_sim, sim_returns, date, period, cfg, log_dir):
    """
    Génère un rapport texte + figure de comparaison des moments statistiques
    entre les rendements réels, les résidus et les simulations (GARCH + EVT).
    """
    from scipy.stats import skew, kurtosis

    # === 1. Calcul des moments statistiques
    stats_dict = {
        "Rendements réels": rets,
        "Résidus standardisés": resid,
        "Résidus simulés (GARCH)": resid_sim,
        "Rendements simulés": sim_returns,
    }

    report_lines = []
    report_lines.append(
        f"=== Diagnostic GARCH — {asset} ({period.upper()}) {date.strftime('%Y-%m-%d')} ===\n"
    )

    stats_summary = []
    for name, data in stats_dict.items():
        data = np.array(data)
        data = data[np.isfinite(data)]
        if len(data) == 0:
            continue
        μ, σ, s, k = np.mean(data), np.std(data), skew(data), kurtosis(data, fisher=False)
        stats_summary.append([name, len(data), μ, σ, s, k])
        report_lines.append(f"{name:25s} | N={len(data):5d} | μ={μ: .5f} | σ={σ: .5f} | skew={s: .3f} | kurt={k: .3f}")

    # === 1.b Tests statistiques complémentaires ===
    from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox, normal_ad

    try:
        ad_stat, ad_pval = normal_ad(resid)
        lb_stat, lb_pval = acorr_ljungbox(resid, lags=[10], return_df=True).iloc[0]
        arch_stat, arch_pval = het_arch(resid, nlags=10)

        report_lines.append("\n--- Tests statistiques ---")
        report_lines.append(f"Anderson-Darling Normalité : stat={ad_stat:.3f}, p={ad_pval:.3f}")
        report_lines.append(f"Ljung-Box Autocorrélation (lag10) : stat={lb_stat:.3f}, p={lb_pval:.3f}")
        report_lines.append(f"ARCH-LM Hétéroscédasticité : stat={arch_stat:.3f}, p={arch_pval:.3f}")
    except Exception as e:
        report_lines.append(f"[WARN] Erreur lors des tests statistiques : {e}")

    # === 2. Sauvegarde du rapport texte
    os.makedirs(os.path.join(log_dir, "garch_diagnostics"), exist_ok=True)
    safe_asset = sanitize_name(asset)
    report_path = os.path.join(log_dir, "garch_diagnostics",
                               f"diag_{safe_asset}_{period}_{date.strftime('%Y%m%d')}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    log_debug(period, date, "SUCCESS", f"Rapport diagnostique sauvegardé : {report_path}",
              asset, log_dir=log_dir, debug=cfg.debug_mode)

    # === 3. Tracé graphique des densités comparées
    plt.figure(figsize=(8, 5))
    colors = ["black", "gray", "steelblue", "darkred"]
    labels = list(stats_dict.keys())

    for i, (name, data) in enumerate(stats_dict.items()):
        data = np.array(data)
        data = data[np.isfinite(data)]
        if len(data) == 0:
            continue
        kde = st.gaussian_kde(data)
        x = np.linspace(np.percentile(data, 1), np.percentile(data, 99), 300)
        plt.plot(x, kde(x), color=colors[i], lw=1.5, label=labels[i])

    plt.title(f"Densités comparées — {asset} ({period.upper()}) {date.strftime('%Y-%m-%d')}",
              fontsize=11, fontweight="bold")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)

    fig_path = os.path.join(cfg.copula_output_dir,
                            f"density_compare_{safe_asset}_{period}_{date.strftime('%Y%m%d')}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    log_debug(period, date, "SUCCESS",
              f"Graphique densités sauvegardé : {fig_path}",
              asset, log_dir=log_dir, debug=cfg.debug_mode)

    return report_path, fig_path


# ==========================================================
# === COMPARAISON VISUELLE : RÉELS vs SIMULÉS ==============
# ==========================================================
def plot_real_vs_simulated(rets, resid, resid_sim, sim_returns, asset, date, period, cfg):
    """
    Crée un graphique 2x2 comparant les distributions :
    - Rendements réels
    - Résidus standardisés réels
    - Résidus simulés
    - Rendements simulés (EVT mixés)
    """
    os.makedirs(cfg.copula_output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    datasets = [
        (rets, "Rendements réels"),
        (resid, "Résidus standardisés"),
        (resid_sim, "Résidus simulés (GARCH)"),
        (sim_returns, "Rendements simulés"),
    ]

    for ax, (data, title) in zip(axes, datasets):
        ax.hist(data, bins=30, density=True, alpha=0.6, color="steelblue")
        try:
            x = np.linspace(min(data), max(data), 200)
            kde = st.gaussian_kde(data)
            ax.plot(x, kde(x), color="red", lw=1.5)
        except Exception:
            pass
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Comparaison distributions – {asset}\n({period.upper()}) {date.strftime('%Y-%m-%d')}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    safe_asset = sanitize_name(asset)
    out_path = os.path.join(cfg.copula_output_dir,
                            f"dist_compare_{safe_asset}_{period}_{date.strftime('%Y%m%d')}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_density_comparison(real_returns, simulated_returns, asset, date, period, cfg):
    """
    Histogrammes côte à côte + KDE pour comparer rendements réels vs simulés.
    """
    os.makedirs(cfg.copula_output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(real_returns, bins=40, density=True, alpha=0.6, label="Réel", color="#1f77b4")
    ax.hist(simulated_returns, bins=40, density=True, alpha=0.4, label="Simulé", color="#ff7f0e")

    try:
        x = np.linspace(
            min(np.min(real_returns), np.min(simulated_returns)),
            max(np.max(real_returns), np.max(simulated_returns)),
            400,
        )
        ax.plot(x, st.gaussian_kde(real_returns)(x), color="#1f77b4", lw=1.5)
        ax.plot(x, st.gaussian_kde(simulated_returns)(x), color="#ff7f0e", lw=1.5)
    except Exception:
        pass

    ax.set_title(
        f"Densités rendements — {asset} ({period.upper()}) {pd.Timestamp(date).date()}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(alpha=0.3)

    safe_asset = sanitize_name(asset)
    out_path = os.path.join(
        cfg.copula_output_dir,
        f"density_returns_{safe_asset}_{period}_{pd.Timestamp(date).strftime('%Y%m%d')}.png",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def compute_dependence_diagnostics(u_df: pd.DataFrame, tickers: list, date, period, cfg):
    """
    Calcule les matrices τ de Kendall + p-values (tests d'indépendance) et les sauvegarde.
    """
    os.makedirs(cfg.copula_output_dir, exist_ok=True)
    tau_matrix = u_df.corr(method="kendall")
    tau_path = os.path.join(
        cfg.copula_output_dir,
        f"kendall_tau_{period}_{pd.Timestamp(date).strftime('%Y%m%d')}.csv",
    )
    tau_matrix.to_csv(tau_path)

    records = []
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            tau, pval = st.kendalltau(u_df.iloc[:, i], u_df.iloc[:, j])
            records.append(
                {
                    "Asset_i": tickers[i],
                    "Asset_j": tickers[j],
                    "Tau": tau,
                    "p_value": pval,
                }
            )

    dep_df = pd.DataFrame(records)
    dep_path = os.path.join(
        cfg.copula_output_dir,
        f"dependence_tests_{period}_{pd.Timestamp(date).strftime('%Y%m%d')}.csv",
    )
    dep_df.to_csv(dep_path, index=False)

    log_debug(
        period,
        date,
        "INFO",
        f"Matrice τ sauvegardée : {tau_path}",
        log_dir=cfg.copula_log_dir,
        debug=cfg.debug_mode,
    )
    log_debug(
        period,
        date,
        "INFO",
        f"Tests de dépendance sauvegardés : {dep_path}",
        log_dir=cfg.copula_log_dir,
        debug=cfg.debug_mode,
    )

# ==========================================================
# === FUSION DES DIAGNOSTICS PAR PÉRIODE ===================
# ==========================================================
def merge_diagnostics_by_period(mode, log_dir="logs", out_dir="processed_data"):
    """
    Fusionne tous les fichiers diag_*.txt et diag_*.csv d'une période donnée (daily/weekly/monthly)
    en un tableau unique 'diagnostics_summary_<mode>.csv'.
    """
    diag_dir = os.path.join(log_dir, "garch_diagnostics")
    all_files = [f for f in os.listdir(diag_dir) if f.startswith("diag_") and f.endswith(".csv") and mode in f]
    if not all_files:
        print(f"Aucun diagnostic CSV trouvé pour {mode}.")
        return

    dfs = []
    for file in all_files:
        try:
            path = os.path.join(diag_dir, file)
            df = pd.read_csv(path)
            df["SourceFile"] = file
            dfs.append(df)
        except Exception as e:
            print(f"Erreur lecture {file} : {e}")

    if not dfs:
        print("Aucun fichier valide à fusionner.")
        return

    df_final = pd.concat(dfs, ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"diagnostics_summary_{mode}.csv")
    df_final.to_csv(out_path, index=False)
    print(f"✅ Diagnostic fusionné sauvegardé : {out_path}")

# ==========================================================
# === MAIN : LANCEMENT GLOBAL ==============================
# ==========================================================
if __name__ == "__main__":
    start = datetime.now()
    print("\n===== 🚀 LANCEMENT COPULA PIPELINE — MULTI-FRÉQUENCE =====")
    print(f"⏱️ Début : {start.strftime('%Y-%m-%d %H:%M:%S')}\n")

    for mode in ["daily", "weekly", "monthly"]:
        process_period(mode)

    print("\n🎯 Terminé :", datetime.now() - start)
    print("📊 Copules générées pour toutes les fréquences.\n")
