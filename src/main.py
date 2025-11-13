"""
MAIN.PY
--------
Pipeline complet orchestrant :
1. Prétraitement
2. Agrégation weekly/monthly
3. Génération top-k + indicateurs
4. Copules (optionnel)
5. Entraînement SAC (variants)
6. Benchmarks
7. Agrégation métriques
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.analytics import save_summary
from src.config import GlobalConfig


STAGES = [
    ("Prétraitement", ["python", "-m", "src.preprocessing"]),
    ("Agrégation weekly/monthly", ["python", "-m", "src.generate_aggregated_data"]),
    ("Top-K & indicateurs", ["python", "-m", "src.data_manager"]),
    ("Copules", ["python", "-m", "src.copula"]),
    ("SAC pipeline", ["python", "-m", "src.train_sac_pipeline"]),
    ("Benchmarks", ["python", "-m", "src.run_benchmarks"]),
]


def run_stage(name: str, command: list[str]) -> bool:
    print(f"\n=== {name} ===")
    try:
        result = subprocess.run(command, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as exc:
        print(f"❌ {name} échoué : {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Pipeline complet BRVM RL")
    parser.add_argument("--skip_copula", action="store_true", help="Ignorer la génération des copules")
    parser.add_argument("--modes", nargs="*", default=["daily", "weekly", "monthly"])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--warmup", type=int, default=2000)
    args = parser.parse_args()

    cfg = GlobalConfig()
    for stage_name, command in STAGES:
        if stage_name == "Copules" and args.skip_copula:
            continue
        if stage_name == "SAC pipeline":
            command = [
                "python",
                "-m",
                "src.train_sac_pipeline",
                "--modes",
                *args.modes,
                "--steps",
                str(args.steps),
                "--warmup",
                str(args.warmup),
            ]
        elif stage_name == "Benchmarks":
            command = ["python", "-m", "src.run_benchmarks", "--modes", *args.modes]
        success = run_stage(stage_name, command)
        if not success:
            sys.exit(1)

    print("\n=== Agrégation des métriques ===")
    save_summary(cfg.paths.output_dir + "/runs", cfg.paths.output_dir + "/metrics/summary.csv")
    print("✅ Pipeline complet terminé.")


if __name__ == "__main__":
    main()
