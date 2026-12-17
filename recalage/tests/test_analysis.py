"""Les résumés restent séparés par partition et n'inventent pas de mesures absentes."""

from analyze import analyze
from common import config, read_json, write_json
from scripts.final_report import build_report


def test_analysis_separates_test_and_keeps_missing_vram(monkeypatch, tmp_path):
    import analyze as analysis

    cfg = config()
    cfg["bootstrap_patients"] = 10
    monkeypatch.setattr(analysis, "config", lambda: cfg)
    bank, benchmark = tmp_path / "bank", tmp_path / "benchmark"
    inputs = []
    for patient, split in [(3, "train"), (8, "test")]:
        for variant in ["identity", "rigid_control", "fold"]:
            metrics = {
                "tre_mean_mm": 1.0 if variant == "identity" else 8.0,
                "n_landmarks": 300,
                "fold_fraction": 0.3 if variant == "fold" else 0,
            }
            write_json(
                bank / f"case{patient:02}" / variant / "result.json",
                {
                    "patient": patient,
                    "split": split,
                    "variant": variant,
                    "synthetic": variant != "identity",
                    "metrics": metrics,
                },
            )
            for condition in ["alignment", "plausibility"]:
                item = {
                    "id": f"p{patient}_{variant}_{condition}",
                    "patient": patient,
                    "split": split,
                    "variant": variant,
                    "condition": condition,
                    "layout": "multiplanar",
                }
                inputs.append(item)
                write_json(
                    benchmark / "responses" / f"{item['id']}.json",
                    {
                        "model": "mock:vision",
                        "input": item,
                        "status": "ok",
                        "repeat": 0,
                        "judgment": {
                            "score": 80 if variant != "fold" else 10,
                            "reason": "mock only",
                        },
                        "latency_client_seconds": 0.1,
                        "vram_board_peak_mib": None,
                    },
                )
    write_json(
        benchmark / "run.json",
        {
            "stage": "final",
            "selected_models": ["mock:vision"],
            "inputs": inputs,
            "config": cfg,
            "frozen": {"layout": "multiplanar"},
        },
    )
    out = tmp_path / "analysis"
    analyze(bank, out, benchmark, include_test=True)
    result = read_json(out / "benchmark_summary.json")
    assert len(result) == 4  # Deux conditions, train et test séparés.
    assert result["mock:vision/alignment/multiplanar/test"]["n_inputs"] == 3
    assert result["mock:vision/alignment/multiplanar/test"]["vram_board_peak_mib"] is None
    assert result["mock:vision/alignment/multiplanar/test"]["mean_repeat_std"] is None
    coverage = read_json(out / "benchmark_coverage.json")["mock:vision"]
    assert coverage["expected_responses"] == 36 and coverage["recorded_responses"] == 12
    build_report(benchmark, bank, out)
    student = read_json(out / "student_summary.json")
    assert student["complete"] is False and student["expected_responses"] == 36
    assert student["valid_responses"] == 12
    assert student["models"]["mock:vision"]["peak_board_vram_gib"] is None
    assert "PARTIEL" in (out / "RAPPORT_FINAL.md").read_text(encoding="utf-8")
    assert (out / "alignement_test.png").is_file()
