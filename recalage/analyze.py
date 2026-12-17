"""Tableaux et figures ; bootstrap par patient, jamais par coupe ou variante."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

from common import config, read_json, write_json


def csv_file(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def correlation(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    value = float(spearmanr(x, y).statistic)
    return value if np.isfinite(value) else None


def auc(scores, labels):
    labels = np.asarray(labels, bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if not n_pos or not n_neg:
        return None
    return float((rankdata(scores)[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def clustered_interval(rows, statistic, n=2000):
    patients = sorted({r["patient"] for r in rows})
    if len(patients) < 2:
        return {"estimate": statistic(rows), "ci95": None, "patients": len(patients)}
    grouped = {p: [r for r in rows if r["patient"] == p] for p in patients}
    rng = np.random.default_rng(32)
    values = []
    for _ in range(n):
        sample = [r for p in rng.choice(patients, len(patients), replace=True) for r in grouped[p]]
        result = statistic(sample)
        if result is not None and np.isfinite(result):
            values.append(result)
    return {
        "estimate": statistic(rows),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist() if values else None,
        "patients": len(patients),
        "valid_bootstraps": len(values),
    }


def analyze(bank, out, benchmark=None, include_test=False):
    cfg = config()
    out.mkdir(parents=True, exist_ok=True)
    records = [read_json(p) for p in bank.glob("case*/*/result.json")]
    records = [r for r in records if include_test or r["split"] != "test"]
    metric_rows = [
        {
            "patient": r["patient"],
            "split": r["split"],
            "variant": r["variant"],
            "synthetic": r["synthetic"],
            **{k: v for k, v in r["metrics"].items() if k != "tre_per_landmark_mm"},
        }
        for r in records
    ]
    csv_file(out / "registration.csv", metric_rows)
    lookup = {(r["patient"], r["variant"]): r["metrics"] for r in records}
    groups = defaultdict(list)
    for record in metric_rows:
        groups[record["variant"]].append(record)
    summary = {
        name: clustered_interval(
            rows,
            lambda rr: float(np.mean([r["tre_mean_mm"] for r in rr])),
            cfg["bootstrap_patients"],
        )
        for name, rows in groups.items()
    }
    write_json(out / "registration_summary.json", summary)
    if metric_rows:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, rows in groups.items():
            rows = sorted(rows, key=lambda r: r["patient"])
            ax.plot(
                [r["patient"] for r in rows], [r["tre_mean_mm"] for r in rows], ".-", label=name
            )
        ax.set(
            xlabel="Patient",
            ylabel="TRE moyenne (mm)",
            title="Banque de recalages — chaque point est un patient",
        )
        ax.legend(ncols=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "registration.png", dpi=160)
        plt.close(fig)
    if not benchmark:
        write_json(out / "benchmark_status.json", {"status": "not_run", "scores": 0})
        return
    responses = [read_json(p) for p in benchmark.glob("responses/*.json")]
    responses = [r for r in responses if include_test or r["input"]["split"] != "test"]
    run = read_json(benchmark / "run.json")
    n_inputs = sum(include_test or r["split"] != "test" for r in run["inputs"])
    n_repeats = 1 if run["stage"] == "pilot" else cfg["repeats"]
    coverage = {
        model: {
            "expected_responses": n_inputs * n_repeats,
            "recorded_responses": sum(r["model"] == model for r in responses),
            "valid_responses": sum(r["model"] == model and r["status"] == "ok" for r in responses),
        }
        for model in run["selected_models"]
    }
    write_json(out / "benchmark_coverage.json", coverage)
    grouped = defaultdict(list)
    for response in responses:
        key = (response["model"], response["input"]["id"])
        grouped[key].append(response)
    judgments = []
    for (model, _), repeats in grouped.items():
        item = repeats[0]["input"]
        valid = [r for r in repeats if r["status"] == "ok"]
        scores = [r["judgment"]["score"] for r in valid]
        judgments.append(
            {
                **item,
                "model": model,
                "score": float(np.mean(scores)) if scores else None,
                "repeat_std": float(np.std(scores)) if len(scores) >= 2 else None,
                "n_valid": len(valid),
                "n_responses": len(repeats),
                "latency_s": float(np.mean([r["latency_client_seconds"] for r in repeats])),
                "latency_server_s": float(
                    np.mean(
                        [
                            r["response"]["total_duration"] / 1e9
                            for r in repeats
                            if "total_duration" in r.get("response", {})
                        ]
                    )
                )
                if any("total_duration" in r.get("response", {}) for r in repeats)
                else None,
                "vram_peak_mib": max(
                    (
                        r["vram_board_peak_mib"]
                        for r in repeats
                        if r["vram_board_peak_mib"] is not None
                    ),
                    default=None,
                ),
                **lookup.get((item["patient"], item["variant"]), {}),
            }
        )
    csv_file(
        out / "judgments.csv",
        [{k: v for k, v in r.items() if k != "tre_per_landmark_mm"} for r in judgments],
    )
    reports = {}
    keys = sorted({(r["model"], r["condition"], r["layout"], r["split"]) for r in judgments})
    for key in keys:
        model, condition, layout, split = key
        rows = [
            r for r in judgments if (r["model"], r["condition"], r["layout"], r["split"]) == key
        ]
        valid = [r for r in rows if r["score"] is not None]
        report = {
            "n_inputs": len(rows),
            "n_valid_inputs": len(valid),
            "n_responses": sum(r["n_responses"] for r in rows),
            "n_valid_responses": sum(r["n_valid"] for r in rows),
            "mean_repeat_std": float(
                np.mean([r["repeat_std"] for r in valid if r["repeat_std"] is not None])
            )
            if any(r["repeat_std"] is not None for r in valid)
            else None,
            "mean_latency_s": float(np.mean([r["latency_s"] for r in rows])),
            "vram_board_peak_mib": max(
                (r["vram_peak_mib"] for r in rows if r["vram_peak_mib"] is not None), default=None
            ),
        }
        if valid and condition == "alignment":
            report["spearman_score_negative_tre"] = clustered_interval(
                valid,
                lambda rr: correlation([r["score"] for r in rr], [-r["tre_mean_mm"] for r in rr]),
                cfg["bootstrap_patients"],
            )
            classified = [
                r
                for r in valid
                if r["tre_mean_mm"] <= cfg["alignment_good_mm"]
                or r["tre_mean_mm"] >= cfg["alignment_bad_mm"]
            ]
            report["auc_good_vs_bad_alignment"] = clustered_interval(
                classified,
                lambda rr: auc(
                    [r["score"] for r in rr],
                    [r["tre_mean_mm"] <= cfg["alignment_good_mm"] for r in rr],
                ),
                cfg["bootstrap_patients"],
            )
        if valid and condition == "alignment":
            conventional = [
                r
                for r in valid
                if r["variant"] in ["rigid", "bspline_early", "bspline_coarse", "bspline"]
            ]
            report["spearman_conventional_only"] = clustered_interval(
                conventional,
                lambda rr: correlation([r["score"] for r in rr], [-r["tre_mean_mm"] for r in rr]),
                cfg["bootstrap_patients"],
            )
        if valid and condition == "plausibility":
            controls = [r for r in valid if r["variant"] in ["identity", "rigid_control", "fold"]]
            report["auc_intact_vs_artificial_fold_control"] = clustered_interval(
                controls,
                lambda rr: auc([r["score"] for r in rr], [r["variant"] != "fold" for r in rr]),
                cfg["bootstrap_patients"],
            )
            # Comparaison appariée ; le rééchantillonnage rigide peut changer le champ de vue.
            pairs = []
            for patient in {r["patient"] for r in controls}:
                values = {r["variant"]: r["score"] for r in controls if r["patient"] == patient}
                if "identity" in values and "rigid_control" in values:
                    pairs.append(
                        {
                            "patient": patient,
                            "delta": values["rigid_control"] - values["identity"],
                        }
                    )
            report["rigid_minus_identity_score"] = clustered_interval(
                pairs,
                lambda rr: float(np.mean([r["delta"] for r in rr])) if rr else None,
                cfg["bootstrap_patients"],
            )
        reports[f"{model}/{condition}/{layout}/{split}"] = report
        if valid:
            fig, ax = plt.subplots(figsize=(5, 4))
            for patient in sorted({r["patient"] for r in valid}):
                rr = [r for r in valid if r["patient"] == patient]
                ax.scatter(
                    [r["tre_mean_mm"] for r in rr],
                    [r["score"] for r in rr],
                    label=f"case{patient:02}",
                )
            ax.set(
                xlabel="TRE (mm)",
                ylabel=f"Score {condition}",
                ylim=(-2, 102),
                title=f"{model} — {split}",
            )
            ax.legend(fontsize=7)
            fig.tight_layout()
            safe = model.replace(":", "_").replace("/", "_")
            fig.savefig(out / f"{safe}_{condition}_{layout}_{split}.png", dpi=150)
            plt.close(fig)
    write_json(out / "benchmark_summary.json", reports)
    disagreements = []
    valid = [r for r in judgments if r["score"] is not None]
    models = sorted({r["model"] for r in valid})
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            for condition in ["alignment", "plausibility"]:
                aa = {r["id"]: r for r in valid if r["model"] == a and r["condition"] == condition}
                bb = {r["id"]: r for r in valid if r["model"] == b and r["condition"] == condition}
                common = sorted(aa.keys() & bb.keys())
                for key in common:
                    disagreements.append(
                        {
                            "model_a": a,
                            "model_b": b,
                            "condition": condition,
                            "id": key,
                            "patient": aa[key]["patient"],
                            "score_gap": abs(aa[key]["score"] - bb[key]["score"]),
                        }
                    )
    csv_file(out / "disagreements.csv", sorted(disagreements, key=lambda r: -r["score_gap"]))
    agreement = {}
    for a in models:
        for b in models:
            if a >= b:
                continue
            for condition in ["alignment", "plausibility"]:
                for split in sorted({r["split"] for r in valid}):
                    aa = {
                        r["id"]: r
                        for r in valid
                        if (r["model"], r["condition"], r["split"]) == (a, condition, split)
                    }
                    bb = {
                        r["id"]: r
                        for r in valid
                        if (r["model"], r["condition"], r["split"]) == (b, condition, split)
                    }
                    paired = [
                        {"patient": aa[k]["patient"], "a": aa[k]["score"], "b": bb[k]["score"]}
                        for k in aa.keys() & bb.keys()
                    ]
                    agreement[f"{a}/{b}/{condition}/{split}"] = {
                        "n_common": len(paired),
                        "spearman": clustered_interval(
                            paired,
                            lambda rr: correlation([r["a"] for r in rr], [r["b"] for r in rr]),
                            cfg["bootstrap_patients"],
                        ),
                        "absolute_gap": clustered_interval(
                            paired,
                            lambda rr: float(np.mean([abs(r["a"] - r["b"]) for r in rr]))
                            if rr
                            else None,
                            cfg["bootstrap_patients"],
                        ),
                    }
    write_json(out / "agreement.json", agreement)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    analyze(args.bank, args.out, args.benchmark, args.include_test)
