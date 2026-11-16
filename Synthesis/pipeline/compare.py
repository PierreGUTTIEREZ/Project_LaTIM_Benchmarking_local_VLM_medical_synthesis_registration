"""Comparer toutes les configurations testées : modèle × prompt × rendu, sur val ou sur test.

Lit tous les results/analysis/<split>_<style>/leaderboard.csv écrits par analyze.py et les
rassemble dans un seul tableau, du meilleur juge au moins bon :

    results/analysis/configurations.csv

    uv run python compare.py               # val et test
    uv run python compare.py --split val   # seulement val (pour choisir la configuration)

On choisit la configuration (modèle, prompt, rendu) sur val, puis on la lance une seule fois
sur test. Deux configurations dont les intervalles de confiance se recouvrent largement ne sont
pas vraiment départagées.
"""

import argparse

import pandas as pd

import config

TARGET = f"spearman_{config.TARGET_METRIC}"
SHOWN = ["split", "style", "model", "prompt_name", "n_images", "coverage",
         TARGET, f"{TARGET}_ci_low", f"{TARGET}_ci_high", "spearman_intra", "auroc",
         "score_std", "n_errors", "latency_s_mean"]


def collect(split=None):
    """Toutes les lignes de leaderboard, avec la partie du split et le rendu en tête."""
    tables = []
    for path in sorted(config.ANALYSIS_DIR.glob("*/leaderboard.csv")):
        part, _, style = path.parent.name.partition("_")
        if not style or (split and part != split):
            continue
        table = pd.read_csv(path)
        table.insert(0, "style", style)
        table.insert(0, "split", part)
        tables.append(table)
    if not tables:
        raise SystemExit(f"Aucun leaderboard dans {config.ANALYSIS_DIR} : lancer d'abord analyze.py.")
    table = pd.concat(tables, ignore_index=True)
    return table.sort_values(["split", TARGET], ascending=[False, False])


def main():
    parser = argparse.ArgumentParser(description="Rassembler les leaderboards de tous les rendus et prompts.")
    parser.add_argument("--split", choices=["val", "test"], help="ne garder qu'une partie du split")
    args = parser.parse_args()

    table = collect(args.split)
    output = config.ANALYSIS_DIR / ("configurations.csv" if not args.split else f"configurations_{args.split}.csv")
    table.to_csv(output, index=False)

    shown = [column for column in SHOWN if column in table.columns]
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_rows", 200):
        print(table[shown].to_string(index=False))
    print(f"\n{len(table)} configurations → {output}")


if __name__ == "__main__":
    main()
