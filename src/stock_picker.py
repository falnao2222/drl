# =============================================================================
# STOCK_PICKER.PY - Sélection dynamique des top-k actifs
# =============================================================================
# Objectif :
#   Implémenter une stratégie de sélection dynamique des top-k actifs basée sur
#   des critères fondamentaux et techniques :
#      1. mu (moyenne des rendements) → rendement attendu
#      2. sigma (écart-type) → risque
#      3. L (liquidité) → volume d'échange normalisé
#      4. D (dividendes) → rendement en dividendes
#
# Fréquences supportées : daily, weekly, monthly
# Résultats : DataFrames horodatés avec scores et sélections top-k
# =============================================================================

import os
import pickle
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Tuple, List, Optional
import logging

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION DU LOGGING
# =============================================================================
class StockPickerLogger:
    """Logger personnalisé pour le stock picking."""
    
    def __init__(self, log_file: str, debug: bool = False):
        self.log_file = log_file
        self.debug = debug
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    def log(self, level: str, message: str, asset: str = None):
        """Enregistre un message avec timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tag = f"[{timestamp}] [{level}]"
        if asset:
            tag += f" [{asset}]"
        msg = f"{tag} {message}"
        
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        
        if self.debug:
            print(msg)
    
    def info(self, message: str, asset: str = None):
        self.log("INFO", message, asset)
    
    def warning(self, message: str, asset: str = None):
        self.log("WARNING", message, asset)
    
    def error(self, message: str, asset: str = None):
        self.log("ERROR", message, asset)


# =============================================================================
# CLASSE PRINCIPALE : STOCK PICKER
# =============================================================================
class DynamicStockPicker:
    """
    Sélection dynamique des top-k actifs selon 4 critères :
    - mu : rendement moyen
    - sigma : volatilité (inversée pour favoriser actifs stables)
    - L : liquidité (volume normalisé)
    - D : dividendes (rendement en dividendes)
    """
    
    def __init__(
        self,
        mode: str = "daily",
        top_k: int = 10,
        window_size: int = 252,
        weights: Dict[str, float] = None,
        log_path: str = None,
        debug: bool = False
    ):
        """
        Initialise le picker.
        
        Args:
            mode: 'daily', 'weekly', ou 'monthly'
            top_k: nombre d'actifs à sélectionner
            window_size: fenêtre d'observation (en jours de bourse)
            weights: poids des critères {mu, sigma, L, D}
            log_path: chemin du fichier log
            debug: affichage en temps réel
        """
        self.mode = mode
        self.top_k = top_k
        self.window_size = window_size
        self.weights = weights or {"mu": 0.25, "sigma": 0.25, "L": 0.25, "D": 0.25}
        self.debug = debug
        
        # Validation des poids
        if not np.isclose(sum(self.weights.values()), 1.0):
            self.weights = {k: v / sum(self.weights.values()) for k, v in self.weights.items()}
            if debug:
                print(f"⚠️  Poids normalisés : {self.weights}")
        
        # Logger
        if log_path:
            self.logger = StockPickerLogger(log_path, debug)
        else:
            self.logger = None
        
        # Cache des résultats
        self.selection_history = {}
        self.scores_history = {}
    
    def _log(self, level: str, message: str, asset: str = None):
        """Log un message."""
        if self.logger:
            getattr(self.logger, level.lower())(message, asset)
    
    def compute_mu(self, returns: pd.Series) -> float:
        """Calcul du rendement moyen annualisé."""
        if len(returns) < 2 or returns.isna().all():
            return 0.0
        
        annual_mu = returns.mean() * 252  # Annualisation
        return max(0.0, annual_mu)  # Pas de rendements négatifs
    
    def compute_sigma(self, returns: pd.Series) -> float:
        """Calcul de la volatilité annualisée."""
        if len(returns) < 2 or returns.isna().all():
            return 1.0
        
        annual_sigma = returns.std() * np.sqrt(252)
        return max(1e-6, annual_sigma)  # Évite division par zéro
    
    def compute_L(self, volumes: pd.Series) -> float:
        """
        Calcul de la liquidité.
        Moyenne du volume normalisé (log(volume + 1))
        """
        if volumes.isna().all() or len(volumes) == 0:
            return 0.0
        
        volumes_clean = volumes.dropna()
        if len(volumes_clean) == 0:
            return 0.0
        
        log_volumes = np.log1p(volumes_clean.values)
        L = log_volumes.mean()
        return max(0.0, L)
    
    def compute_D(self, dividends: pd.Series) -> float:
        """
        Calcul du rendement en dividendes.
        Moyenne des dividendes normalisée.
        """
        if dividends.isna().all() or len(dividends) == 0:
            return 0.0
        
        dividends_clean = dividends.dropna()
        if len(dividends_clean) == 0:
            return 0.0
        
        return dividends_clean.mean()
    
    def normalize_criterion(self, values: np.ndarray, criterion_name: str) -> np.ndarray:
        """
        Normalise les critères dans [0, 1].
        Pour sigma : on inverse car on veut minimiser (score plus faible = meilleur)
        """
        if len(values) == 0:
            return values
        
        min_val = np.nanmin(values)
        max_val = np.nanmax(values)
        
        if np.isclose(max_val, min_val):
            normalized = np.ones_like(values) * 0.5
        else:
            normalized = (values - min_val) / (max_val - min_val)
        
        # Inversion pour sigma
        if criterion_name == "sigma":
            normalized = 1.0 - normalized
        
        return np.nan_to_num(normalized, nan=0.0)
    
    def compute_scores(
        self,
        all_data: pd.DataFrame,
        fundamentals: pd.DataFrame,
        date: pd.Timestamp
    ) -> pd.DataFrame:
        """
        Calcul des scores pour tous les actifs à une date donnée.
        
        Args:
            all_data: DataFrame des prix (colonnes multi-index : Ticker, Price)
            fundamentals: DataFrame des données fondamentales
            date: date d'évaluation
        
        Returns:
            DataFrame avec scores (mu, sigma, L, D, score_global)
        """
        # Extraction du ticker depuis les colonnes
        tickers = all_data.columns.get_level_values("Ticker").unique()
        scores_list = []
        
        for ticker in tickers:
            try:
                # === Calcul de MU ===
                # Rendements sur la fenêtre
                ticker_data = all_data[ticker].loc[:date]
                
                if len(ticker_data) < 2:
                    continue
                
                ticker_data = ticker_data.tail(self.window_size)
                prices = ticker_data["Close"].dropna()
                
                if len(prices) < 2:
                    continue
                
                returns = prices.pct_change().dropna()
                mu = self.compute_mu(returns)
                
                # === Calcul de SIGMA ===
                sigma = self.compute_sigma(returns)
                
                # === Calcul de L (liquidité) ===
                volumes = ticker_data.get("Volume", pd.Series(dtype=float))
                L = self.compute_L(volumes)
                
                # === Calcul de D (dividendes) ===
                try:
                    ticker_fund = fundamentals.loc[(slice(None), ticker), :]
                    dividends = ticker_fund.get("dividende_last_year", pd.Series(dtype=float))
                    D = self.compute_D(dividends)
                except (KeyError, TypeError):
                    D = 0.0
                
                scores_list.append({
                    "Ticker": ticker,
                    "mu": mu,
                    "sigma": sigma,
                    "L": L,
                    "D": D,
                    "observation_count": len(returns)
                })
            
            except Exception as e:
                self._log("warning", f"Erreur calcul scores pour {ticker}: {str(e)}", ticker)
                continue
        
        # Conversion en DataFrame
        scores_df = pd.DataFrame(scores_list)
        
        if len(scores_df) == 0:
            self._log("error", f"Aucun score calculé à {date.date()}")
            return pd.DataFrame()
        
        # Normalisation des critères
        for criterion in ["mu", "sigma", "L", "D"]:
            scores_df[f"{criterion}_norm"] = self.normalize_criterion(
                scores_df[criterion].values, criterion
            )
        
        # Score global pondéré
        scores_df["score_global"] = (
            self.weights["mu"] * scores_df["mu_norm"]
            + self.weights["sigma"] * scores_df["sigma_norm"]
            + self.weights["L"] * scores_df["L_norm"]
            + self.weights["D"] * scores_df["D_norm"]
        )
        
        return scores_df.sort_values("score_global", ascending=False)
    
    def select_topk(
        self,
        all_data: pd.DataFrame,
        fundamentals: pd.DataFrame,
        date: pd.Timestamp
    ) -> Tuple[List[str], pd.DataFrame]:
        """
        Sélection des top-k actifs pour une date donnée.
        
        Returns:
            (liste des tickers sélectionnés, DataFrame avec tous les scores)
        """
        scores_df = self.compute_scores(all_data, fundamentals, date)
        
        if len(scores_df) == 0:
            self._log("error", f"Aucun score à {date.date()}")
            return [], scores_df
        
        # Sélection du top-k
        top_k_df = scores_df.head(self.top_k)
        selected_tickers = top_k_df["Ticker"].tolist()
        
        self._log("info", f"Sélectionné {len(selected_tickers)}/{len(scores_df)} actifs")
        
        return selected_tickers, scores_df
    
    def generate_rebalancing_dates(
        self,
        all_data: pd.DataFrame,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp
    ) -> List[pd.Timestamp]:
        """
        Génère les dates de rééquilibrage selon le mode.
        """
        available_dates = all_data.index.get_level_values(0).unique()
        available_dates = available_dates[(available_dates >= start_date) & (available_dates <= end_date)]
        
        if self.mode == "daily":
            return sorted(available_dates)
        
        elif self.mode == "weekly":
            # Dernier jour de chaque semaine
            rebalancing_dates = []
            for date in sorted(available_dates):
                if date.weekday() == 4:  # Vendredi
                    rebalancing_dates.append(date)
            return rebalancing_dates if rebalancing_dates else sorted(available_dates[::5])
        
        elif self.mode == "monthly":
            # Dernier jour de bourse de chaque mois
            rebalancing_dates = []
            current_month = None
            
            for date in sorted(available_dates):
                if date.month != current_month:
                    current_month = date.month
                    rebalancing_dates.append(date)
            
            return rebalancing_dates if rebalancing_dates else sorted(available_dates[::21])
        
        else:
            raise ValueError(f"Mode invalide : {self.mode}")
    
    def run(
        self,
        all_data: pd.DataFrame,
        fundamentals: pd.DataFrame,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        save_path: str = None
    ) -> Dict[str, Dict]:
        """
        Lance le processus complet de sélection pour toutes les dates de rééquilibrage.
        
        Args:
            all_data: DataFrame des prix
            fundamentals: DataFrame des données fondamentales
            start_date, end_date: période d'analyse
            save_path: chemin de sauvegarde (pickle)
        
        Returns:
            Dictionary {date: {tickers: [...], scores_df: DataFrame}}
        """
        self._log("info", f"Démarrage stock picking ({self.mode}) — {start_date.date()} à {end_date.date()}")
        
        # Dates de rééquilibrage
        rebalancing_dates = self.generate_rebalancing_dates(all_data, start_date, end_date)
        self._log("info", f"Nombre de rééquilibrages : {len(rebalancing_dates)}")
        
        results = {}
        
        for i, date in enumerate(rebalancing_dates):
            try:
                selected_tickers, scores_df = self.select_topk(all_data, fundamentals, date)
                
                results[date] = {
                    "tickers": selected_tickers,
                    "scores": scores_df,
                    "count": len(selected_tickers)
                }
                
                if (i + 1) % max(1, len(rebalancing_dates) // 10) == 0:
                    self._log("info", f"Progression : {i + 1}/{len(rebalancing_dates)}")
            
            except Exception as e:
                self._log("error", f"Erreur à {date.date()}: {str(e)}")
                continue
        
        self._log("info", f"Stock picking terminé — {len(results)} dates traitées")
        
        # Sauvegarde
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                pickle.dump(results, f)
            self._log("info", f"Résultats sauvegardés : {save_path}")
        
        self.selection_history = results
        return results


# =============================================================================
# UTILITAIRES POUR COMPARAISON DES 3 MODES
# =============================================================================
class StockPickerComparator:
    """
    Classe pour comparer les 3 stratégies de rééquilibrage (daily, weekly, monthly)
    et analyser les statistiques comparatives.
    """
    
    def __init__(self, log_path: str = None):
        self.log_path = log_path
        self.results = {}
        self.stats = {}
    
    def run_all_modes(
        self,
        all_data: pd.DataFrame,
        fundamentals: pd.DataFrame,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        top_k: int = 10,
        window_size: int = 252,
        weights: Dict[str, float] = None
    ) -> Dict[str, Dict]:
        """
        Lance stock picking pour les 3 modes et collecte les résultats.
        """
        modes = ["daily", "weekly", "monthly"]
        
        # Fenêtres adaptées par mode
        window_sizes = {
            "daily": 252,
            "weekly": 124,
            "monthly": 36
        }
        
        for mode in modes:
            print(f"\n🔄 Traitement du mode : {mode.upper()}")
            
            picker = DynamicStockPicker(
                mode=mode,
                top_k=top_k,
                window_size=window_sizes.get(mode, window_size),
                weights=weights,
                log_path=self.log_path,
                debug=True
            )
            
            self.results[mode] = picker.run(
                all_data,
                fundamentals,
                start_date,
                end_date,
                save_path=None  # Sera sauvegardé plus tard
            )
        
        return self.results
    
    def compute_statistics(self) -> Dict:
        """Calcule des statistiques comparatives."""
        stats = {}
        
        for mode, results in self.results.items():
            dates = list(results.keys())
            
            if len(dates) == 0:
                continue
            
            # Extraction des tickers sélectionnés par date
            all_selections = [results[d]["tickers"] for d in dates]
            
            # Concentration : ratio tickers uniques / (top_k * nombre de dates)
            unique_tickers = set()
            for sel in all_selections:
                unique_tickers.update(sel)
            
            # Stabilité : taux de changement entre deux sélections
            turnover = self._compute_turnover(all_selections)
            
            # Scores moyens
            all_scores = [results[d]["scores"] for d in dates if len(results[d]["scores"]) > 0]
            
            avg_score = np.mean([df["score_global"].mean() for df in all_scores]) if all_scores else 0.0
            
            stats[mode] = {
                "nb_dates": len(dates),
                "nb_tickers_unique": len(unique_tickers),
                "concentration": len(unique_tickers) / (10 * len(dates)) if len(dates) > 0 else 0,
                "turnover_mean": np.mean(turnover) if turnover else 0.0,
                "turnover_std": np.std(turnover) if turnover else 0.0,
                "avg_score": avg_score
            }
        
        self.stats = stats
        return stats
    
    def _compute_turnover(self, selections: List[List[str]]) -> List[float]:
        """Calcule le turnover (taux de changement) entre sélections consécutives."""
        turnovers = []
        
        for i in range(1, len(selections)):
            prev_set = set(selections[i - 1])
            curr_set = set(selections[i])
            
            # Nombre d'actifs qui changent / nombre d'actifs total
            changes = len(prev_set.symmetric_difference(curr_set))
            turnover = changes / max(len(prev_set), len(curr_set)) if max(len(prev_set), len(curr_set)) > 0 else 0
            turnovers.append(turnover)
        
        return turnovers
    
    def print_summary(self):
        """Affiche un résumé comparatif."""
        print("\n" + "="*80)
        print(" COMPARAISON DES 3 STRATÉGIES DE RÉÉQUILIBRAGE ")
        print("="*80)
        
        if not self.stats:
            print("❌ Aucune statistique calculée. Exécutez compute_statistics() d'abord.")
            return
        
        summary_df = pd.DataFrame(self.stats).T
        print("\n" + summary_df.to_string())
        
        print("\n" + "="*80)
        print("📊 INTERPRÉTATION :")
        print("="*80)
        print("  • concentration : ratio tickers uniques / total sélections")
        print("      - Plus faible = plus stable (moins de diversification)")
        print("      - Plus haut = plus dynamique (plus de changements)")
        print("\n  • turnover_mean : taux de changement moyen entre rééquilibrages")
        print("      - Plus bas = stratégie plus stable")
        print("      - Plus haut = stratégie plus réactive")
        print("\n  • avg_score : score moyen des actifs sélectionnés")
        print("      - Plus haut = meilleure sélection en moyenne")
        print("\n" + "="*80)
        
        return summary_df


# =============================================================================
# SCRIPT DE TEST
# =============================================================================
if __name__ == "__main__":
    print("\n🧪 Test du module Stock Picker\n")
    
    # Chemins
    base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_path = os.path.join(base_path, "processed_data")
    log_path = os.path.join(base_path, "logs", "stock_picking_log.txt")
    
    # Chargement des données
    try:
        with open(os.path.join(data_path, "all_data.pkl"), "rb") as f:
            all_data = pickle.load(f)
        
        with open(os.path.join(data_path, "fundamentals_panel.pkl"), "rb") as f:
            fundamentals = pickle.load(f)
        
        print(f"✅ Données chargées")
        print(f"   - all_data shape: {all_data.shape}")
        print(f"   - fundamentals shape: {fundamentals.shape}")
    
    except Exception as e:
        print(f"❌ Erreur chargement données : {e}")
        exit(1)
    
    # Dates de test
    start_date = pd.Timestamp("2022-01-01")
    end_date = pd.Timestamp("2022-12-31")
    
    # Test individual mode
    print("\n📋 Test Stock Picker (mode DAILY)\n")
    picker = DynamicStockPicker(
        mode="daily",
        top_k=10,
        window_size=252,
        weights={"mu": 0.25, "sigma": 0.25, "L": 0.25, "D": 0.25},
        log_path=log_path,
        debug=True
    )
    
    results = picker.run(all_data, fundamentals, start_date, end_date)
    
    print(f"\n✅ Stock picking complété — {len(results)} dates de rééquilibrage")
    if len(results) > 0:
        first_date = list(results.keys())[0]
        print(f"\nExemple ({first_date.date()}):")
        print(f"  Actifs sélectionnés : {results[first_date]['tickers']}")
    
    print("\n" + "="*80)
