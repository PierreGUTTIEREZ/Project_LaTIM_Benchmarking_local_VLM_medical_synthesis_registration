import pytest

from common import digest, write_json
from scripts.mechanistic.analyze import write_predictions
from scripts.mechanistic.compare_qwen4 import STAGE, compare


def fold(key, score, label, parent="compression", case=3):
    return dict(key=key, case=case, actual=float(label == "positive"), score=score,
                parent=[case, parent], label=label, family="factorial", format="plein_champ",
                regime="controlled", task="folds", stage=STAGE, method="raw_linear_controlled",
                mode="single", target="label", family_holdout=None)


def save_evaluation(root, model, rows, dataset="same-panels"):
    branch = digest([STAGE, "folds", "controlled"])[:20]
    folder = root / "evaluation" / model
    experiment = folder / "experiments" / branch
    experiment.mkdir(parents=True, exist_ok=True)
    write_predictions(experiment / "predictions.jsonl.gz", rows)
    write_json(folder / "bilan.json", dict(planned=6, scored=6, branches=[branch], stages=[STAGE]))
    write_json(folder / "evaluation.json", dict(
        dataset=dataset, config=dict(seed=42, confidence=.95, bootstrap_replicates=50),
        code={"evaluation.py": "same"}, stages=None, missing=[],
    ))


def test_comparison_uses_common_support_and_matched_fold_controls(tmp_path):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    qwen4 = [fold("p", .8, "positive"), fold("n", .3, "hard_negative"),
             fold("other", .9, "hard_negative", parent="other"),
             fold("w", .1, "witness"), fold("unshared", .1, "positive")]
    qwen = [dict(p, score=.5) for p in qwen4[:-1]]
    gemma = [dict(p, score=.9-p["score"]) for p in qwen4[:-1]]
    save_evaluation(candidate, "qwen4", qwen4)
    save_evaluation(reference, "qwen", qwen)
    save_evaluation(reference, "gemma", gemma)
    result = compare(candidate, reference, ("qwen", "gemma"))
    coverage = next(r for r in result["coverage"] if r["task"] == "folds" and r["examples"])
    assert coverage["examples"] == 3
    assert coverage["available"] == {"qwen4": 4, "qwen": 3, "gemma": 3}
    pairs = [r for r in result["comparisons"] if r["metric"] == "within_fold_pair"]
    assert [(r["model"], r["pairs"], r["matched_groups"], r["delta_mean"]) for r in pairs] == [
        ("qwen", 1, 1, .5), ("gemma", 1, 1, 1.0),
    ]


def test_comparison_rejects_a_changed_corpus_or_truth(tmp_path):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    rows = [fold("p", .6, "positive"), fold("n", .4, "hard_negative")]
    save_evaluation(candidate, "qwen4", rows)
    save_evaluation(reference, "qwen", rows, dataset="other-panels")
    with pytest.raises(ValueError, match="incompatibles.*dataset"):
        compare(candidate, reference, ("qwen",))
    save_evaluation(reference, "qwen", [dict(rows[0], parent=[3, "elsewhere"]), rows[1]])
    with pytest.raises(ValueError, match="incompatible.*parent"):
        compare(candidate, reference, ("qwen",))
