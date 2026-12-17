"""Command line for the final pTVreg VLM benchmark. Run from the station checkout."""

import argparse
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common import bind_run, read_json, sha256, write_json
from final_engine import (
    MODELS,
    PROBES,
    ModelUnavailable,
    cpu_templates,
    engine_inventory,
    probe_model,
    qualification,
    required_probe,
    run_model,
)
from final_inputs import CALIBRATION, prepare
from final_manifest import make_manifest


def patients(value):
    result = sorted({int(x) for x in value.split(",")})
    if not result or not set(result).issubset(range(1, 11)):
        raise argparse.ArgumentTypeError("Expected a comma-separated subset of 1–10")
    return result


def run_gpu(args):
    if sys.platform != "linux":
        raise RuntimeError("Run inference on the authorized Linux station")
    from gpu import check_deadline, gpu_session

    scope = "pilot" if args.action == "qualify" or args.partition == "pilot" else "final"
    with gpu_session(args.reservation, scope=scope) as deadline:

        def check():
            check_deadline(deadline)
            if deadline is None:
                return 900
            remaining = deadline - timedelta(minutes=5) - datetime.now(timezone.utc)
            return max(1, min(900, int(remaining.total_seconds())))

        args.output.mkdir(parents=True, exist_ok=True)
        models = engine_inventory(args.cache)
        selected = args.models or list(models)
        if args.action == "qualify":
            for model in selected:
                state = args.output / f"{model}.qualification.json"
                done = qualification(args.output, model, models[model])
                if state.exists() and read_json(state).get("finalized"):
                    if len(done) != len(models[model]["modes"]) * len(PROBES):
                        raise ValueError(f"Invalid finalized qualification: {model}")
                    continue
                try:
                    probe_model(args.cache, args.output, model, models[model], check)
                except ModelUnavailable as exc:
                    write_json(args.output / f"{model}.startup_failure.json", {"error": str(exc)})
                    rows = [
                        done.get(
                            (mode, name),
                            dict(mode=mode, name=name, status="engine_unavailable", error=str(exc)),
                        )
                        for mode in models[model]["modes"]
                        for name in PROBES
                    ]
                    write_json(state, dict(inventory=models[model], rows=rows, finalized=True))
                    print(
                        f"{model}: engine unavailable, details in the qualification log", flush=True
                    )
        else:
            manifest = read_json(args.manifest)
            freeze = read_json(args.freeze)
            if manifest["common"] != freeze["common"] or freeze[
                "qualification_sha256"
            ] != qualification_hashes(args.quality):
                raise ValueError(
                    "Manifest or qualification does not match the frozen common format"
                )
            blocked = set(args.blocks or ())
            rows = [
                r
                for r in manifest["rows"]
                if r["partition"] == args.partition
                and (not blocked or blocked.intersection(r["blocks"]))
            ]
            if not rows:
                raise ValueError("No planned inputs in requested subset")
            bind_run(
                args.output,
                dict(
                    stage="ptvreg-final",
                    manifest_sha256=sha256(args.manifest),
                    freeze_sha256=sha256(args.freeze),
                    partition=args.partition,
                    blocks=args.blocks,
                    inventory=models,
                ),
            )
            for model in selected:
                try:
                    run_model(
                        args.cache,
                        args.manifest.parent,
                        args.output,
                        args.quality,
                        model,
                        models[model],
                        rows,
                        args.limit,
                        args.modes,
                        check,
                    )
                except ModelUnavailable as exc:
                    write_json(args.output / f"{model}.startup_failure.json", {"error": str(exc)})
                    print(
                        f"{model}: engine unavailable; its pending requests can be resumed",
                        flush=True,
                    )


def qualification_hashes(quality):
    files = sorted(quality.glob("*.qualification.json"))
    return {p.name: sha256(p) for p in files}


def freeze(quality, output):
    qualified = {}
    for key, (_, _, modes) in MODELS.items():
        doc = read_json(quality / f"{key}.qualification.json")
        records = {(r["mode"], r["name"]): r["status"] for r in doc["rows"]}
        if not doc.get("finalized") or records.keys() != {(m, p) for m in modes for p in PROBES}:
            raise ValueError(f"Incomplete qualification for {key}")
        qualified[key] = {m: {p: records[m, p] for p in PROBES} for m in modes}
    all_modes = [probes for model in qualified.values() for probes in model.values()]
    common = "series16" if all(q["series16"] == "ok" for q in all_modes) else "mosaic3"
    doc = dict(
        common=common,
        qualifying_probe="series16" if common == "series16" else "mosaic",
        qualification_sha256=qualification_hashes(quality),
        statuses=qualified,
    )
    if output.exists() and read_json(output) != doc:
        raise ValueError("Existing freeze differs; use a new file")
    write_json(output, doc)
    return common


def budget(manifest, quality):
    counts = Counter((r["partition"], required_probe(r)) for r in manifest["rows"])
    out = {}
    for key, (_, _, modes) in MODELS.items():
        path = quality / f"{key}.qualification.json" if quality else None
        probes = read_json(path)["rows"] if path and path.exists() else []
        info = {(r["mode"], r["name"]): r for r in probes}
        for mode in modes:
            for partition in sorted(set(p for p, _ in counts)):
                acc = Counter()
                for (p, kind), n in counts.items():
                    if p != partition:
                        continue
                    probe = info.get((mode, kind)) or {}
                    acc["planned"] += n
                    if probe.get("status") == "ok":
                        acc["qualified"] += n
                        acc["probe_extrapolation_seconds"] += n * probe["wall_seconds"]
                    elif not probe:
                        acc["pending_qualification"] += n
                    else:
                        acc["unqualified"] += n
                out[f"{key}/{mode}/{partition}"] = dict(acc)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    for name in ("source", "audit", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--cases", required=True, type=patients)
    p.add_argument("--calibration", type=Path)
    m = sub.add_parser("manifest")
    for name in ("inputs", "output"):
        m.add_argument("--" + name, required=True, type=Path)
    m.add_argument("--cases", required=True, type=patients)
    m.add_argument("--historical", type=Path)
    m.add_argument("--common", choices=["series16", "mosaic3"], required=True)
    m.add_argument("--blocks", nargs="+")
    m.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    placement = sub.add_parser("placement")
    for field in ("manifest", "inputs", "masks"):
        placement.add_argument(field, type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("output", type=Path)
    strong = sub.add_parser("prepare-strong")
    for field in ("inputs", "masks", "output"):
        strong.add_argument(field, type=Path)
    strong.add_argument("--cases", type=patients, required=True)
    extend = sub.add_parser("extend-strong")
    for field in ("manifest", "inputs", "strong"):
        extend.add_argument(field, type=Path)
    a = sub.add_parser("atlas")
    a.add_argument("manifest", type=Path)
    a.add_argument("output", type=Path)
    f = sub.add_parser("freeze")
    f.add_argument("quality", type=Path)
    f.add_argument("output", type=Path)
    e = sub.add_parser("budget")
    e.add_argument("manifest", type=Path)
    e.add_argument("output", type=Path)
    e.add_argument("--quality", type=Path)
    s = sub.add_parser("inventory")
    s.add_argument("cache", type=Path)
    s.add_argument("output", type=Path)
    t = sub.add_parser("cpu-templates")
    t.add_argument("cache", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--models", nargs="+", choices=list(MODELS))
    t.add_argument("--stress", action="store_true")
    r = sub.add_parser("report")
    for field in ("manifest", "results", "output"):
        r.add_argument(field, type=Path)
    for name in ("qualify", "run"):
        g = sub.add_parser(name)
        for field in ("cache", "output", "reservation"):
            g.add_argument("--" + field, required=True, type=Path)
        g.add_argument("--models", nargs="+", choices=list(MODELS))
        if name == "run":
            for field in ("manifest", "quality", "freeze"):
                g.add_argument("--" + field, required=True, type=Path)
            g.add_argument("--partition", choices=["pilot", "exploratory"], required=True)
            g.add_argument("--limit", type=int)
            g.add_argument("--blocks", nargs="+")
            g.add_argument("--modes", nargs="+")
    args = cli.parse_args()
    if args.action == "prepare":
        choices = read_json(args.calibration) if args.calibration else CALIBRATION
        if max(args.cases) > 2 and args.calibration is None:
            p.error("Use a calibration file frozen after pilots 1–2")
        prepare(args.source, args.output, args.audit, args.cases, choices)
        if args.cases == [1, 2] and args.calibration is None:
            write_json(args.output / "calibration.json", choices)
    elif args.action == "manifest":
        make_manifest(
            args.inputs,
            args.output,
            args.cases,
            args.common,
            args.blocks,
            args.historical,
            args.workers,
        )
    elif args.action == "inventory":
        write_json(args.output, engine_inventory(args.cache))
    elif args.action == "placement":
        from final_placement import add_placement

        print(add_placement(args.manifest, args.inputs, args.masks))
    elif args.action == "verify":
        from final_readiness import verify_manifest

        print(verify_manifest(args.manifest, args.output))
    elif args.action == "prepare-strong":
        from final_severity import prepare_strong

        prepare_strong(args.inputs, args.masks, args.output, args.cases)
    elif args.action == "extend-strong":
        from final_severity import add_strong

        print(add_strong(args.manifest, args.inputs, args.strong))
    elif args.action == "cpu-templates":
        cpu_templates(args.cache, args.output, args.models, args.stress)
    elif args.action == "freeze":
        print(freeze(args.quality, args.output))
    elif args.action == "budget":
        write_json(args.output, budget(read_json(args.manifest), args.quality))
    elif args.action == "atlas":
        from final_reports import atlas

        atlas(args.manifest, args.output)
    elif args.action == "report":
        from final_reports import report

        report(args.manifest, args.results, args.output)
    else:
        run_gpu(args)


if __name__ == "__main__":
    main()
