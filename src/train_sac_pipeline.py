"""
TRAIN_SAC_PIPELINE.PY
---------------------
Script d'orchestration multi-fréquence / multi-variants pour entraîner l'agent
SAC sur la BRVM, avec ou sans copule dans l'état.

Étapes :
    1. Charger les données preprocessées (prix, indicateurs, top-k).
    2. Construire l'environnement `PortfolioEnv` (baseline ou copula-aware).
    3. Entraîner l'agent SAC et sauvegarder les métriques/checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import pandas as pd

from src.agent import SACAgent, train_sac
from src.config import get_config, GlobalConfig
from src.environment import PortfolioEnv


@dataclass
class Variant:
    name: str
    use_copula_features: bool


VARIANTS = [
    Variant("sac_baseline", use_copula_features=False),
    Variant("sac_copula", use_copula_features=True),
]


def build_env(cfg: GlobalConfig, mode: str, variant: Variant) -> PortfolioEnv:
    env = PortfolioEnv.from_processed_data(cfg, mode)
    # TODO : injecter les features/copules quand elles seront structurées
    return env


def run_variant(cfg: GlobalConfig, mode: str, variant: Variant, total_steps: int, warmup: int, eval_interval: int):
    env = build_env(cfg, mode, variant)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = SACAgent(state_dim, action_dim, config=cfg)
    logs = train_sac(env, agent, total_steps=total_steps, warmup_steps=warmup, eval_interval=eval_interval)

    run_dir = os.path.join(cfg.paths.output_dir, "runs", variant.name, mode)
    os.makedirs(run_dir, exist_ok=True)
    agent.save(os.path.join(run_dir, "checkpoint.pt"))
    with open(os.path.join(run_dir, "train_logs.json"), "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    equity_df = pd.DataFrame(env.equity_history, columns=["date", "equity"])
    equity_df["return"] = equity_df["equity"].pct_change().fillna(0.0)
    equity_df.to_csv(os.path.join(run_dir, "equity_curve.csv"), index=False)
    weights = pd.DataFrame(env.get_weights_history())
    if not weights.empty:
        weights.to_csv(os.path.join(run_dir, "weights_history.csv"), index=False)
    turnover = pd.DataFrame(env.get_turnover_history(), columns=["date", "turnover"])
    if not turnover.empty:
        turnover.to_csv(os.path.join(run_dir, "turnover.csv"), index=False)
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Orchestrateur SAC multi-fréquence/multi-variants")
    parser.add_argument("--modes", nargs="*", default=["daily", "weekly", "monthly"])
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--warmup", type=int, default=1_000)
    parser.add_argument("--eval_interval", type=int, default=1_000)
    args = parser.parse_args()

    for mode in args.modes:
        cfg = get_config(mode)
        for variant in VARIANTS:
            print(f"\n=== Entraînement {variant.name} — mode {mode} ===")
            try:
                run_variant(cfg, mode, variant, args.steps, args.warmup, args.eval_interval)
                print(f"✅ Terminé : {variant.name} ({mode})")
            except Exception as exc:
                print(f"❌ Échec {variant.name} ({mode}) : {exc}")


if __name__ == "__main__":
    main()
