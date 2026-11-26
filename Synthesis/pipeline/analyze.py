"""Analyse de la campagne 2 : les VLM classent-ils correctement les sCT corrects d'un même patient ?

Rattache les jugements (results/v2/judgements.csv) aux métriques du banc d'essai grâce à item_id,
puis compare, pour chaque configuration (modèle, consigne, affichage), les notes aux métriques.

    uv run python analyze.py --testbench <val/large/testbench.csv> <val/cerveau/...> --phase1 \\
        --outdir ../results/v2/analysis/phase1 --select display
    uv run python analyze.py --testbench <val/cerveau/testbench.csv> --outdir ../results/v2/analysis/phase2 --select config
    uv run python analyze.py --testbench <test/cerveau/testbench.csv> --baseline-from <val/cerveau/testbench.csv> \\
        --outdir ../results/v2/analysis/test

Écrit dans le dossier de sortie :

    leaderboard.csv          une ligne par configuration, de la meilleure à la moins bonne (spearman_intra),
                             plus une ligne « référence » : le juge qui ne regarde pas l'image
    comparisons.csv          chaque configuration comparée à la meilleure, sur les mêmes patients
    by_center.csv            spearman_intra par hôpital, et sans le centre C
    correlations.csv         pour chaque métrique (coupes, volume, dose) : corrélation sur tous les sCT
                             (spearman_<métrique>) et à anatomie égale (intra_<métrique>)
    generators.csv           qualité de chaque générateur de sCT
    scores_and_metrics.csv   chaque jugement (note, explication) avec les métriques du sCT
    selection.json           le choix fait (--select display ou --select config)

Pour le test final, --selected <phase2/selection.json> marque la configuration choisie sur val
(colonne selected_on_val) : c'est son résultat sur test qui compte. Les autres lignes du test ne
servent qu'à titre indicatif (choisir après coup la meilleure sur test fausserait le résultat).

Colonnes principales du leaderboard (toutes orientées : +1 = le VLM donne les meilleures notes
aux meilleurs sCT, 0 = au hasard) :

    spearman_intra (+ _ci_low, _ci_high)
        la mesure principale : pour chaque patient, corrélation de rang entre les notes de ses
        sCT et leur MAE (coupes montrées), puis moyenne sur les patients. Intervalle de
        confiance à 95 % par bootstrap sur les patients.
    pair_accuracy (+ _ci_low, _ci_high), n_pairs
        pour les paires de sCT d'un même patient dont les MAE diffèrent d'au moins
        PAIR_MIN_DIFF_HU : part des paires où le meilleur sCT a la meilleure note (0,5 = hasard,
        une égalité de notes compte pour une demi-paire).
    spearman_global          corrélation sur tous les sCT, patients mélangés
    auroc                    séparation des sCT sous / au-dessus de ACCEPTABLE_THRESHOLD HU
    gain_vs_oracle           filtrage : garder la moitié la mieux notée, comparé à l'oracle et au hasard
    score_std                dispersion des notes (proche de 0 : le VLM met toujours la même note)

La référence « ordre des générateurs » donne à chaque sCT la note du rang moyen de son
générateur (appris sur --baseline-from, par défaut sur les mêmes données) : elle classe les sCT
sans regarder l'image. Un VLM utile doit faire mieux qu'elle.

Les métriques de dose (sct_generation/dose.py) sont ajoutées automatiquement si elles existent.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import config

IMAGE_METRICS = ["mae_hu_slice", "psnr_db_slice", "ssim_slice", "mae_hu", "psnr_db", "ssim"]
DOSE_METRICS = ["gamma", "dose_diff", "ptv_d98", "ptv_d2", "body_dmean"]
JUDGE_KEY = ["model", "prompt_name", "display"]
BASELINE_NAME = "(référence) ordre des générateurs"


# --- Lecture des données ------------------------------------------------------------

def load_testbench(paths, phase1_only):
    frames = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise SystemExit(f"{path} introuvable : lancer d'abord make_testbench.py.")
        frame = pd.read_csv(path)
        frame, _ = add_dose_metrics(frame, path)
        frames.append(frame)
    testbench = pd.concat(frames, ignore_index=True)
    if phase1_only:
        testbench = testbench[testbench["phase1"] == 1]
    return testbench


def add_dose_metrics(testbench, testbench_csv):
    """Ajoute les métriques de dose de dose.py (work/testbench_v2/<split>/dose_metrics.csv), s'il a tourné."""
    dose_csv = testbench_csv.parent.parent / "dose_metrics.csv"
    if not dose_csv.exists():
        return testbench, []
    dose = pd.read_csv(dose_csv).drop_duplicates(["patient_id", "generator", "modality"], keep="last")
    wide = dose.pivot_table(index=["patient_id", "generator"], columns="modality", values=DOSE_METRICS)
    wide.columns = [f"{metric}_{modality}" for metric, modality in wide.columns]
    return testbench.merge(wide.reset_index(), on=["patient_id", "generator"], how="left"), list(wide.columns)


def load_judgements(path):
    """Renvoie (jugements réussis, jugements restés en erreur), sans doublons."""
    if not path.exists():
        raise SystemExit(f"{path} introuvable : lancer d'abord benchmark.py.")
    judgements = pd.read_csv(path, dtype={"error": str, "assessment": str, "retry_errors": str})
    key = ["model", "prompt_name", "item_id"]
    judgements["error"] = judgements["error"].fillna("")
    empty = (judgements["error"] == "") & (judgements["assessment"].fillna("").str.strip() == "")
    judgements.loc[empty, "error"] = "ValueError: explication vide"
    ok = judgements[judgements["error"] == ""].drop_duplicates(key, keep="last")
    failed = judgements[judgements["error"] != ""].drop_duplicates(key, keep="last")
    failed = failed.merge(ok[key], on=key, how="left", indicator=True)
    failed = failed[failed["_merge"] == "left_only"].drop(columns="_merge")
    return ok.drop(columns=["display"], errors="ignore"), failed.drop(columns=["display"], errors="ignore")


# --- Statistiques -------------------------------------------------------------------

def oriented(value, metric):
    """Change le signe pour les métriques où plus bas = meilleur (voir LOWER_IS_BETTER)."""
    return -value if metric in config.LOWER_IS_BETTER else value


def correlation(scores, values, metric):
    """Spearman orienté entre les notes et une métrique ; 0 si les notes sont toutes identiques."""
    scores = np.asarray(scores, dtype=float)
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(scores) & np.isfinite(values)
    scores, values = scores[keep], values[keep]
    if len(scores) < 3:
        return np.nan
    if np.ptp(scores) == 0 or np.ptp(values) == 0:
        return 0.0
    return oriented(float(spearmanr(scores, values)[0]), metric)


def per_patient(data, metric):
    """Par patient : corrélation de ses sCT, et paires nettes bien ordonnées (nombre, total)."""
    rows = []
    better_is_lower = metric in config.LOWER_IS_BETTER
    for patient_id, group in data.groupby("patient_id"):
        scores = group["score"].to_numpy(dtype=float)
        values = group[metric].to_numpy(dtype=float)
        agree, total = 0.0, 0
        for i in range(len(scores)):
            for j in range(i + 1, len(scores)):
                if abs(values[i] - values[j]) < config.PAIR_MIN_DIFF_HU:
                    continue
                best, worst = (i, j) if (values[i] < values[j]) == better_is_lower else (j, i)
                total += 1
                agree += 1.0 if scores[best] > scores[worst] else 0.5 if scores[best] == scores[worst] else 0.0
        rows.append({"patient_id": patient_id, "center": group["center"].iloc[0],
                     "intra": correlation(scores, values, metric) if len(scores) >= 3 else np.nan,
                     "agree": agree, "pairs": total})
    return pd.DataFrame(rows)


def summarize(patients, rng, n=None):
    """spearman_intra et pair_accuracy, avec intervalles de confiance par bootstrap sur les patients."""
    n = n or config.BOOTSTRAP_SAMPLES
    intra = patients["intra"].to_numpy(dtype=float)
    agree = patients["agree"].to_numpy(dtype=float)
    pairs = patients["pairs"].to_numpy(dtype=float)
    result = {"spearman_intra": np.nanmean(intra) if np.isfinite(intra).any() else np.nan,
              "pair_accuracy": agree.sum() / pairs.sum() if pairs.sum() else np.nan,
              "n_pairs": int(pairs.sum())}
    if len(patients) >= 2:
        draws = rng.integers(0, len(patients), size=(n, len(patients)))
        with np.errstate(invalid="ignore"):
            intra_samples = np.nanmean(intra[draws], axis=1)
            pair_samples = agree[draws].sum(axis=1) / pairs[draws].sum(axis=1)
        for name, samples in (("spearman_intra", intra_samples), ("pair_accuracy", pair_samples)):
            low, high = np.nanpercentile(samples, [2.5, 97.5]) if np.isfinite(samples).any() else (np.nan, np.nan)
            result[f"{name}_ci_low"], result[f"{name}_ci_high"] = low, high
    return result


def bootstrap_global(data, metric, rng):
    """Intervalle de confiance de la corrélation sur tous les sCT, par bootstrap sur les patients."""
    rows_of = data.groupby("patient_id").indices
    patients = list(rows_of)
    scores, values = data["score"].to_numpy(dtype=float), data[metric].to_numpy(dtype=float)
    samples = []
    for _ in range(config.BOOTSTRAP_SAMPLES):
        drawn = rng.integers(0, len(patients), size=len(patients))
        rows = np.concatenate([rows_of[patients[i]] for i in drawn])
        samples.append(correlation(scores[rows], values[rows], metric))
    samples = np.asarray(samples, dtype=float)
    if not np.isfinite(samples).any():
        return np.nan, np.nan
    return tuple(np.nanpercentile(samples, [2.5, 97.5]))


def auroc(scores, positive):
    """Probabilité qu'un sCT acceptable ait une meilleure note qu'un sCT non acceptable."""
    scores = np.asarray(scores, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    n_positive, n_negative = int(positive.sum()), int((~positive).sum())
    if n_positive == 0 or n_negative == 0:
        return np.nan
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def filtering_gain(data, metric):
    """Garder la part KEEP_FRACTION la mieux notée : 1 = aussi bien que l'oracle, 0 = pas mieux que le hasard."""
    values = data[metric].to_numpy(dtype=float)
    scores = data["score"].to_numpy(dtype=float)
    n_keep = max(1, int(round(config.KEEP_FRACTION * len(values))))
    cutoff = np.sort(scores)[::-1][n_keep - 1]
    above, tied = scores > cutoff, scores == cutoff
    weights = above.astype(float)
    weights[tied] = (n_keep - above.sum()) / tied.sum()
    best_first = np.sort(values) if metric in config.LOWER_IS_BETTER else np.sort(values)[::-1]
    random_mean, judge_mean, oracle_mean = values.mean(), (weights * values).sum() / n_keep, best_first[:n_keep].mean()
    gain = (random_mean - judge_mean) / (random_mean - oracle_mean) if random_mean != oracle_mean else np.nan
    return {"gain_vs_oracle": gain, f"{metric}_kept_judge": judge_mean,
            f"{metric}_kept_random": random_mean, f"{metric}_kept_oracle": oracle_mean}


# --- Tableaux -----------------------------------------------------------------------

def judge_row(data, n_testbench, n_errors, rng):
    target = config.TARGET_METRIC
    patients = per_patient(data, target)
    low, high = bootstrap_global(data, target, rng)
    attempts = pd.to_numeric(data.get("attempt", pd.Series(1, index=data.index)), errors="coerce").fillna(1)
    return {
        "n_scts": len(data),
        "n_patients": data["patient_id"].nunique(),
        "coverage": len(data) / n_testbench if n_testbench else np.nan,
        "n_errors": n_errors,
        "n_retried": int((attempts > 1).sum()),
        "score_mean": data["score"].mean(),
        "score_std": data["score"].std(ddof=0),
        **summarize(patients, rng),
        "spearman_global": correlation(data["score"], data[target], target),
        "spearman_global_ci_low": low,
        "spearman_global_ci_high": high,
        "spearman_intra_volume": per_patient(data, "mae_hu")["intra"].mean(),
        "auroc": auroc(data["score"], data[config.ACCEPTABLE_METRIC] < config.ACCEPTABLE_THRESHOLD),
        **filtering_gain(data, target),
        "latency_s_mean": data["latency_s"].mean() if "latency_s" in data else np.nan,
        "vram_gb": data["vram_gb"].max() if "vram_gb" in data else np.nan,
    }, patients


def baseline_scores(data, reference):
    """Note de la référence : moins la MAE moyenne du générateur, apprise sur `reference`."""
    order = reference.drop_duplicates(["patient_id", "generator"]).groupby("generator")[config.TARGET_METRIC].mean()
    out = data.drop_duplicates(["patient_id", "generator"]).copy()
    out["score"] = -out["generator"].map(order)
    return out


def tables(merged, failed, testbench, reference, rng):
    rows, by_center, correlations, patients_of = [], [], [], {}
    metrics = [m for m in IMAGE_METRICS if m in merged] + \
        [c for c in merged.columns if any(c.startswith(d + "_") for d in DOSE_METRICS)]

    judges = list(merged.groupby(JUDGE_KEY, sort=False))
    baseline = baseline_scores(testbench, reference)
    judges.append(((BASELINE_NAME, "", ""), baseline))

    for key, data in judges:
        model, prompt_name, display = key
        n_testbench = (testbench["display"] == display).sum() if display else baseline.shape[0]
        n_errors = len(failed[(failed["model"] == model) & (failed["prompt_name"] == prompt_name)
                              & (failed["display"] == display)]) if display else 0
        row, patients = judge_row(data, n_testbench, n_errors, rng)
        if model == BASELINE_NAME:   # ses « notes » sont des MAE moyennes : leur dispersion ne veut rien dire
            row["score_mean"] = row["score_std"] = np.nan
        rows.append({"model": model, "prompt_name": prompt_name, "display": display, **row})
        patients_of[key] = patients

        centers = {"tous": patients, f"sans {config.SEEN_CENTER}": patients[patients["center"] != config.SEEN_CENTER]}
        centers.update({f"centre {c}": patients[patients["center"] == c] for c in sorted(patients["center"].unique())})
        by_center.append({"model": model, "prompt_name": prompt_name, "display": display,
                          **{name: subset["intra"].mean() for name, subset in centers.items()}})
        correlations.append({"model": model, "prompt_name": prompt_name, "display": display,
                             **{f"spearman_{m}": correlation(data["score"], data[m], m) for m in metrics},
                             **{f"intra_{m}": per_patient(data, m)["intra"].mean() for m in metrics}})

    leaderboard = pd.DataFrame(rows).sort_values(config.SELECTION_METRIC, ascending=False, na_position="last")
    return leaderboard, pd.DataFrame(by_center), pd.DataFrame(correlations), patients_of


def comparisons(leaderboard, patients_of, rng):
    """Chaque configuration contre la meilleure, sur les patients communs (bootstrap apparié)."""
    eligible = leaderboard[(leaderboard["model"] != BASELINE_NAME) & (leaderboard["coverage"] >= 0.9)]
    if eligible.empty:
        return pd.DataFrame()
    best = tuple(eligible.iloc[0][JUDGE_KEY])
    best_patients = patients_of[best].set_index("patient_id")["intra"]
    rows = []
    for key, patients in patients_of.items():
        other = patients.set_index("patient_id")["intra"]
        common = best_patients.index.intersection(other.index)
        diff = (best_patients[common] - other[common]).to_numpy(dtype=float)
        diff = diff[np.isfinite(diff)]
        if key == best or len(diff) < 2:
            continue
        draws = rng.integers(0, len(diff), size=(config.BOOTSTRAP_SAMPLES, len(diff)))
        samples = diff[draws].mean(axis=1)
        rows.append({"best_model": best[0], "best_prompt": best[1], "best_display": best[2],
                     "model": key[0], "prompt_name": key[1], "display": key[2], "n_patients": len(diff),
                     "intra_difference": diff.mean(),
                     "ci_low": np.percentile(samples, 2.5), "ci_high": np.percentile(samples, 97.5),
                     "share_of_draws_best_not_better": float((samples <= 0).mean())})
    return pd.DataFrame(rows).sort_values("intra_difference")


def generator_table(testbench):
    volumes = testbench.drop_duplicates(["patient_id", "generator"])
    table = volumes.groupby("generator").agg(
        n_patients=("patient_id", "nunique"),
        mae_hu_mean=("mae_hu", "mean"),
        mae_hu_slice_mean=("mae_hu_slice", "mean"),
        psnr_db_mean=("psnr_db", "mean"),
        ssim_mean=("ssim", "mean"),
    )
    by_center = volumes.pivot_table(index="generator", columns="center", values="mae_hu", aggfunc="mean")
    by_center.columns = [f"mae_hu_center_{c}" for c in by_center.columns]
    # Écart, pour un même patient, entre son meilleur et son moins bon sCT : la difficulté de la tâche.
    spread = volumes.groupby("patient_id")[config.TARGET_METRIC].agg(lambda v: v.max() - v.min())
    table = table.join(by_center).reset_index()
    table.attrs["spread"] = spread
    return table


def select(leaderboard, mode):
    """Choix automatique : le meilleur affichage (phase 1) ou la meilleure configuration (phase 2)."""
    judges = leaderboard[(leaderboard["model"] != BASELINE_NAME) & (leaderboard["coverage"] >= 0.9)]
    if judges.empty:
        raise SystemExit("Aucune configuration assez complète (couverture < 90 %) pour choisir.")
    metric = config.SELECTION_METRIC
    if mode == "display":
        # Affichage dont la moyenne sur les modèles est la meilleure : un choix qui ne dépend pas d'un seul modèle.
        per_display = judges.groupby("display")[metric].mean().sort_values(ascending=False)
        return {"display": per_display.index[0], "metric": metric,
                "by_display": {d: round(float(v), 4) for d, v in per_display.items()}}
    best = judges.iloc[0]
    return {"model": best["model"], "prompt": best["prompt_name"], "display": best["display"],
            "metric": metric, "value": round(float(best[metric]), 4)}


# --- Programme principal ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyse de la campagne 2 : leaderboard des configurations.")
    parser.add_argument("--testbench", nargs="+", required=True, help="un ou plusieurs testbench.csv")
    parser.add_argument("--judgements", default=config.DEFAULT_RESULTS_CSV, help="CSV produit par benchmark.py")
    parser.add_argument("--phase1", action="store_true", help="seulement les patients de la phase 1")
    parser.add_argument("--baseline-from", nargs="+", help="banc(s) d'essai où apprendre l'ordre des générateurs")
    parser.add_argument("--models", nargs="+", help="ne garder que ces modèles")
    parser.add_argument("--prompts", nargs="+", help="ne garder que ces consignes")
    parser.add_argument("--select", choices=["display", "config"], help="écrire le choix dans selection.json")
    parser.add_argument("--selected", help="selection.json de la phase 2 : marquer la configuration choisie sur val")
    parser.add_argument("--outdir", required=True, help="dossier de sortie")
    args = parser.parse_args()

    testbench = load_testbench(args.testbench, args.phase1)
    reference = load_testbench(args.baseline_from, False) if args.baseline_from else testbench
    ok, failed = load_judgements(Path(args.judgements))
    if args.models:
        ok, failed = ok[ok["model"].isin(args.models)], failed[failed["model"].isin(args.models)]
    if args.prompts:
        ok, failed = ok[ok["prompt_name"].isin(args.prompts)], failed[failed["prompt_name"].isin(args.prompts)]

    merged = ok.merge(testbench, on="item_id", how="inner")
    failed = failed.merge(testbench[["item_id", "display"]], on="item_id", how="inner")
    if merged.empty:
        raise SystemExit("Aucun jugement ne correspond à ce banc d'essai : vérifier --testbench et --judgements.")

    output = Path(args.outdir)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.SEED)

    print(f"{len(merged)} jugements rattachés à {testbench['item_id'].nunique()} sCT "
          f"({testbench['patient_id'].nunique()} patients, affichages : {', '.join(sorted(testbench['display'].unique()))}).")
    generators = generator_table(testbench)
    spread = generators.attrs["spread"]
    print(f"Écart de MAE entre le meilleur et le moins bon sCT d'un patient : médiane {spread.median():.0f} HU "
          f"({spread.min():.0f} à {spread.max():.0f}).")

    leaderboard, by_center, correlations, patients_of = tables(merged, failed, testbench, reference, rng)
    chosen = None
    if args.selected:
        with open(args.selected, encoding="utf-8") as f:
            chosen = json.load(f)
        leaderboard.insert(0, "selected_on_val", (
            (leaderboard["model"] == chosen["model"]) & (leaderboard["prompt_name"] == chosen["prompt"])
            & (leaderboard["display"] == chosen["display"])).astype(int))
    leaderboard.round(4).to_csv(output / "leaderboard.csv", index=False)
    comparisons(leaderboard, patients_of, rng).round(4).to_csv(output / "comparisons.csv", index=False)
    by_center.round(4).to_csv(output / "by_center.csv", index=False)
    correlations.round(4).to_csv(output / "correlations.csv", index=False)
    generators.round(3).to_csv(output / "generators.csv", index=False)
    merged.to_csv(output / "scores_and_metrics.csv", index=False)

    shown = ["model", "prompt_name", "display", "n_scts", "coverage", "spearman_intra", "spearman_intra_ci_low",
             "spearman_intra_ci_high", "pair_accuracy", "spearman_global", "score_std", "latency_s_mean"]
    print(f"\nLeaderboard (mesure principale : {config.SELECTION_METRIC}, corrélations orientées) :")
    print(leaderboard[shown].round(3).to_string(index=False))

    if chosen:
        row = leaderboard[leaderboard["selected_on_val"] == 1]
        baseline = leaderboard[leaderboard["model"] == BASELINE_NAME].iloc[0]
        if row.empty:
            print(f"\nLa configuration choisie sur val ({chosen}) n'a pas été jugée ici.")
        else:
            row = row.iloc[0]
            print(f"\nConfiguration choisie sur val : {row['model']}, consigne {row['prompt_name']}, affichage {row['display']}")
            print(f"  spearman_intra {row['spearman_intra']:.3f} [{row['spearman_intra_ci_low']:.3f} ; "
                  f"{row['spearman_intra_ci_high']:.3f}]   pair_accuracy {row['pair_accuracy']:.3f}   "
                  f"({row['n_patients']} patients)")
            print(f"  référence sans image : spearman_intra {baseline['spearman_intra']:.3f}, "
                  f"pair_accuracy {baseline['pair_accuracy']:.3f}")

    if args.select:
        choice = select(leaderboard, args.select)
        with open(output / "selection.json", "w", encoding="utf-8") as f:
            json.dump(choice, f, ensure_ascii=False, indent=2)
        print(f"\nChoix ({args.select}) : {choice}")
    print(f"\nRésultats dans {output}")


if __name__ == "__main__":
    main()
