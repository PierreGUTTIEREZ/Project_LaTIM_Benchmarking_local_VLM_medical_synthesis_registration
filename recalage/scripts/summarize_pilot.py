"""Agrégats partageables : aucun PNG patient ni justification médicale exportée."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("analysis", type=Path)
args = parser.parse_args()
rows = [json.loads(p.read_text()) for p in sorted((args.run / "responses").glob("*.json"))]
groups = defaultdict(list)
for row in rows:
    groups[row["model"]].append(row)
models = {}
for model, rr in groups.items():
    valid = [r for r in rr if r["status"] == "ok"]
    peaks = [r["vram_board_peak_mib"] for r in rr if r.get("vram_board_peak_mib") is not None]
    scores = {}
    for condition in ["alignment", "plausibility"]:
        for layout in ["axial", "multiplanar"]:
            for variant in ["identity", "rigid_control", "bspline", "fold"]:
                scores[f"{condition}/{layout}/{variant}"] = [
                    {"patient": r["input"]["patient"], "score": r["judgment"]["score"]}
                    for r in valid
                    if (r["input"]["condition"], r["input"]["layout"], r["input"]["variant"])
                    == (condition, layout, variant)
                ]
    models[model] = {
        "responses": len(rr),
        "status": dict(Counter(r["status"] for r in rr)),
        "median_latency_s": statistics.median(r["latency_client_seconds"] for r in rr),
        "peak_board_vram_mib": max(peaks, default=None),
        "score_distribution": dict(Counter(r["judgment"]["score"] for r in valid)),
        "reason_max_characters": max((len(r["judgment"]["reason"]) for r in valid), default=None),
        "scores": scores,
        "invalid": [
            {
                "input": r["input"]["id"],
                "error": r.get("error"),
                "done_reason": r.get("response", {}).get("done_reason"),
            }
            for r in rr
            if r["status"] != "ok"
        ],
    }
timing = []
for path in Path("/home/student/coordination/campagnes").glob("groupe32-*.json"):
    receipt = json.loads(path.read_text())
    if str(args.run) in receipt.get("command", []) and receipt.get("ended"):
        seconds = (
            datetime.fromisoformat(receipt["ended"]) - datetime.fromisoformat(receipt["started"])
        ).total_seconds()
        timing.append({"gpu_session_seconds": seconds, "status": receipt["status"]})
summary = {
    "responses": len(rows),
    "models": models,
    "timing": timing,
    "complete": (args.run / "status.json").exists(),
    "process_exit": (args.run / "process-exit.txt").read_text().strip(),
}
out = args.run / "student_summary.json"
out.write_text(json.dumps(summary, indent=2))
print(
    json.dumps(
        {
            **summary,
            "models": {m: {k: v for k, v in r.items() if k != "scores"} for m, r in models.items()},
        },
        indent=2,
    )
)
