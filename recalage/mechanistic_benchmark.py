"""Campagne mécaniste reprenable des encodeurs visuels DIR-Lab."""

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import digest, read_json, sha256, write_json
from embedding_benchmark import PROJECT, VLM, output_lock
from gpu import check_deadline, gpu_session, reservation_end
from scripts.embedding_encoder import VISUAL_SHAPES
from scripts.mechanistic.audit import audit_dataset
from scripts.mechanistic.data import prepare_dataset, read_dataset
from scripts.mechanistic.encoder import DECLARED_STAGES, smoke_encoder
from scripts.mechanistic.features import extract_model, panel_schedule
from scripts.mechanistic.resolution import build_resolution, read_resolution
from scripts.mechanistic.shared_gpu import SHARED_GPU_PAUSED, SharedVRAMGuard, SharedVRAMPressure

ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = PROJECT / "cache/embeddings-visuels-20261204"
DEFAULT_RUNTIME = PROJECT / "cache/embeddings-mecanistes-20261204/runtime.json"
DEFAULT_OUTPUT = PROJECT / "runs/embeddings-mecanistes-20261204"


def sources_stamp(names):
    return {name: sha256(ROOT / name) for name in names}


def config_stamp(args, config):
    files = ("scripts/mechanistic/data.py", "scripts/mechanistic/geometry.py", "scripts/mechanistic/storage.py",
             "scripts/mechanistic/pixels.py", "scripts/embedding_panels.py", "embedding_benchmark.py",
             "final_inputs.py", "final_severity.py", "final_manifest.py")
    paths = {k: str(getattr(args, k).resolve()) if getattr(args, k) else None for k in (
        "registration", "manifest", "companion", "bank", "strong_bank", "masks")}
    cases = sorted(args.cases or config["pilot_cases"] + config["test_cases"])
    return digest(dict(config=config, sources=sources_stamp(files), cases=cases, paths=paths))


def validate_config(config):
    setup_cases = config["pilot_cases"] + config["test_cases"]
    if config["schema"] != 1 or sorted(setup_cases) != list(range(1,11)) or config["pilot_cases"] != [1,2]:
        raise ValueError("Le protocole attend les 10 cas DIR-Lab et les cas 1–2 en développement")
    if (config["cache_dtype"] != "float32" or config["disk_budget_gib"] <= 0
            or not 0 < config["minimum_patch_coverage"] <= 1 or config["spatial_features"] < 1):
        raise ValueError("Configuration du cache ou du support invalide")


def filtered(args, examples):
    return [r for r in examples if (not args.tasks or r["task"] in args.tasks)
            and (not args.regimes or r["regime"] in args.regimes)]


def load(args, config, prepare=False):
    root = args.output/"dataset"
    if prepare:
        rows, stamp = prepare_dataset(args, config, config_stamp(args, config))
        rows, stamp = build_resolution(root, rows, stamp, config)
    else:
        rows, stamp = read_dataset(root)
        rows, stamp = read_resolution(root, rows, stamp)
        # Source overrides belong to build-manifest; read-only stages reuse it.
    rows = filtered(args, rows)
    if not rows:
        raise ValueError("Aucun exemple pour le filtre demandé")
    return rows, stamp


def gpu_mode(args):
    return "cpu" if args.device == "cpu" else "shared" if args.shared_gpu else "exclusive"


def proof(args, model, shared=None):
    path = args.output / "smoke" / args.device / f"{model}.json"
    identity = digest(dict(instrument=sha256(args.instrument), model_cache=str(args.model_dir.resolve()),
                           code=sources_stamp(("scripts/mechanistic/encoder.py", "scripts/embedding_encoder.py"))))
    if path.exists():
        old = read_json(path)
        if old.get("verification") != identity:
            raise ValueError(f"Prévol incompatible pour {model}")
        return old
    if shared is not None:
        shared.check(before_load=True)
    result = smoke_encoder(args.model_dir, args.instrument, model, args.device)
    result["verification"] = identity
    write_json(path, result)
    return result


def hold_reservation(args, *, inherit=False):
    if args.device == "cpu":
        return contextlib.nullcontext((None, None) if inherit else None)
    if args.reservation is None:
        raise ValueError("Fichier de réservation obligatoire pour le GPU")
    record = read_json(args.reservation)
    expected = (Path.home() / "coordination/gpu0.lock").resolve()
    if Path(record["lock"]).resolve() != expected or record.get("scope") not in {"pilot", "final"}:
        raise ValueError("Réservation de groupe32 sur le verrou commun attendue")
    if args.action == "run" and record["scope"] != "final":
        raise ValueError("Le run complet demande une réservation de phase finale")
    if args.action == "extract" and record["scope"] != "final" and args.limit_panels is None:
        raise ValueError("Une réservation pilote demande une limite de panneaux")
    def admit_shared():
        SharedVRAMGuard().check(before_load=True)

    return gpu_session(args.reservation, scope=record["scope"], inherit_lock=inherit,
                       admission=admit_shared if args.shared_gpu else None)


def inherited_deadline(args):
    if args.device == "cpu":
        return None
    record = read_json(args.reservation)
    lock = (Path.home() / "coordination/gpu0.lock").resolve()
    if Path(record["lock"]).resolve() != lock or not os.path.samestat(lock.stat(), os.fstat(args.lock_fd)):
        raise ValueError("Le processus d'extraction doit hériter du verrou de campagne")
    import fcntl
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return reservation_end(record, record["scope"], datetime.now(timezone.utc))


def run_worker(args, model, phase, reservation, lock_fd, cap=None):
    cmd = [sys.executable, str(Path(__file__)), "_worker", "--config", str(args.config.resolve()),
           "--output", str(args.output.resolve()), "--model-dir", str(args.model_dir.resolve()),
           "--instrument", str(args.instrument.resolve()), "--device", args.device,
           "--models", model, "--phase", phase]
    for field in ("tasks", "regimes", "stages"):
        if values := getattr(args, field):
            cmd += ["--" + field, *values]
    if cap is not None:
        cmd += ["--limit-panels", str(cap)]
    if reservation is not None:
        cmd += ["--reservation", str(reservation.resolve()), "--lock-fd", str(lock_fd)]
    if args.shared_gpu:
        cmd += ["--shared-gpu"]
    log = args.output / "logs" / f"{model}-{phase}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{model} · {phase} ({log.name})", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{datetime.now(timezone.utc).isoformat()} · {phase}\n")
        stream.flush()
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                 pass_fds=(lock_fd,) if lock_fd is not None else ())
        try:
            return child.wait(), log
        except KeyboardInterrupt:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            raise


def extract(args, config, examples, stamps, model, deadline, pilot_only=False, shared=None):
    token = digest(dict(dataset=stamps, selection=digest([r["key"] for r in examples]),
                        native=sources_stamp(("scripts/mechanistic/features.py", "scripts/mechanistic/encoder.py"))))
    def check():
        check_deadline(deadline)
        if shared is not None:
            shared.check()

    @contextlib.contextmanager
    def sampler():
        if args.device == "cpu":
            yield []
        else:
            from final_engine import sample_vram
            check_deadline(deadline)
            if shared is not None:
                shared.check(before_load=True)
            with sample_vram() as samples:
                yield samples
    return extract_model(args.output / "dataset", args.output / "features", examples, config, args.model_dir,
                         args.instrument, model, args.device, token, args.limit_panels, args.stages or [],
                         check, sampler, pilot_only=pilot_only)


def worker(args, config):
    model = args.models[0]
    deadline = inherited_deadline(args)
    check_deadline(deadline)
    shared = SharedVRAMGuard() if args.shared_gpu else None
    if args.phase == "smoke":
        result = proof(args, model, shared)
        print(json.dumps({k:result[k] for k in ("parity", "identity", "fp16_max_distance_error")}, ensure_ascii=False))
    else:
        examples, stamps = load(args, config)
        result = extract(args, config, examples, stamps, model, deadline, args.phase=="profile", shared)
        if args.phase == "profile":
            planned, *_ = panel_schedule(examples, config)
            profile = result["panel_cost"]
            n = len(profile)
            estimate = dict(model=model, estimated_panels=len(planned), recorded_panels=n,
                            end_to_end_seconds=(len(planned) * sum(v["wall_seconds"] for v in profile)/n) if n else None,
                            approximate_cache_gib=(len(planned)*sum(v["bytes"] for v in profile)/n/2**30) if n else None,
                            peak_device_mib=result["peak_device_mib"], timing_source="stratified subset",
                            run_mode=gpu_mode(args) if result["written"] else "cached",
                            cached_timings=n-result["written"])
            path = args.output / "smoke" / args.device / f"{model}-profile.json"
            if result["written"] or not path.exists():
                write_json(path,estimate)
        print(json.dumps({k:v for k,v in result.items() if k != "panel_cost"}, ensure_ascii=False))


def analyze(args, config, examples, stamps, models):
    from scripts.mechanistic.analyze import evaluate_model
    from scripts.mechanistic.scoring import score_model
    state = {}
    for model in models:
        try:
            scores = score_model(examples, args.output/"dataset", args.output/"features", model,
                                 args.output/"scoring", config, digest(stamps), args.allow_partial)
            result = evaluate_model(examples, args.output/"scoring"/model, args.output/"evaluation"/model,
                                    config, stamps, args.stages)
            state[model] = dict(state="complete", scored=scores["scored"], summary=result)
        except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
            state[model] = dict(state="incomplete", error=str(exc))
            print(f"{model} · analyse interrompue ({exc})", file=sys.stderr, flush=True)
        write_json(args.output/"analysis-status.json", state)
    if all(s["state"]!="complete" for s in state.values()):
        raise RuntimeError("Aucun modèle n'a terminé l'analyse")
    return [m for m,s in state.items() if s["state"]=="complete"]


def report_run(args, config, examples, models):
    from scripts.mechanistic.report import report
    return report(args.output/args.report_name, args.output/"dataset", examples,
                  {m:args.output/"evaluation"/m for m in models},
                  {m:args.output/"scoring"/m for m in models}, config, args.vlm_root,
                  args.output/"baselines-pixels")


def run_phases(args, deadline, fd, run, status_path):
    complete = []
    for phase in ("smoke", "profile", "extract"):
        for model in args.models:
            progress = run["models"].setdefault(model, {})
            required = {"smoke": None, "profile": "smoke", "extract": "profile"}[phase]
            if required and progress.get(required, {}).get("exit_code", 1):
                continue
            try:
                check_deadline(deadline)
            except RuntimeError as err:
                run["interruption"] = str(err)
                write_json(status_path,run)
                return complete
            cap = args.profile_panels if phase == "profile" else None
            rc, log = run_worker(args, model, phase, args.reservation if fd else None, fd, cap)
            progress[phase] = dict(exit_code=rc, log=log.name)
            if args.shared_gpu and rc == SHARED_GPU_PAUSED:
                run["interruption"] = f"Marge de VRAM du mode partagé insuffisante ou non mesurable. Voir {log.name}."
                write_json(status_path,run)
                return complete
            write_json(status_path,run)
            if phase == "extract" and rc == 0:
                complete.append(model)
        if phase == "profile":
            receipts = args.output/"smoke"/args.device
            profiles = [read_json(receipts/f"{m}-profile.json") for m in args.models
                        if run["models"][m].get("profile", {}).get("exit_code") == 0]
            run["profiles"] = profiles
            run["pilot_extrapolation"] = dict(
                end_to_end_seconds=sum(p["end_to_end_seconds"] or 0 for p in profiles),
                cache_gib=sum(p["approximate_cache_gib"] or 0 for p in profiles),
                free_gib=shutil.disk_usage(args.output).free / 2**30)
            write_json(status_path,run)
            print(json.dumps(run["pilot_extrapolation"], ensure_ascii=False), flush=True)
    return complete


def full_run(args, config):
    from scripts.mechanistic.report import frozen_judgments
    examples, stamps = load(args, config, prepare=True)
    validated = audit_dataset(args.output/"dataset",examples,config)
    write_json(args.output/"dataset-audit.json",validated)
    frozen_judgments(args.output/"dataset", examples, args.vlm_root, args.models,
                     args.output/args.report_name/"jugements-figes.json")
    planned, pilot, audit, exact = panel_schedule(examples, config)
    run = dict(examples=len(examples), unique_panels=len(planned), pilot_panels=len(pilot),
               dense_panels=len(audit), exact_projection_panels=len(exact), gpu_mode=gpu_mode(args), models={})
    status_path = args.output/"campaign.json"
    write_json(status_path,run)
    if args.dry_run:
        return run
    with hold_reservation(args, inherit=True) as (deadline, fd):
        complete = run_phases(args, deadline, fd, run, status_path)
    if not complete:
        raise RuntimeError("Aucun modèle complet. Consulter campaign.json et les journaux avant la reprise.")
    run["analysis_models"] = analyze(args, config, examples, stamps, complete)
    if not args.skip_pixel_heads:
        from scripts.mechanistic.pixel_heads import pixel_heads
        pixels = pixel_heads(args.output/"baselines-pixels", args.output/"dataset", examples, config)
        run["pixel_heads"] = {k: pixels[k] for k in ("resolution", "torch", "cnn_import_error")}
    run["report"] = report_run(args, config, examples, run["analysis_models"])
    run["remaining_models"] = [m for m in args.models if m not in run["analysis_models"]]
    write_json(status_path,run)
    return run


def parser():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("action", choices=("build-manifest","validate","plan","smoke","profile","extract","score",
                                       "evaluate","pixel-heads","report","run","_worker"))
    cmd.add_argument("--config", type=Path, default=ROOT/"mechanistic_config.json")
    cmd.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cmd.add_argument("--instrument", type=Path, default=DEFAULT_RUNTIME)
    cmd.add_argument("--model-dir", type=Path, default=DEFAULT_CACHE)
    cmd.add_argument("--vlm-root", type=Path, default=VLM)
    cmd.add_argument("--report-name", default="rapport", help="Nom du dossier de rapport dans la campagne")
    cmd.add_argument("--registration", type=Path, default=Path(os.getenv("LATIM_REGISTRATION_DIR", Path.home() / "registration")).expanduser())
    cmd.add_argument("--bank", type=Path, default=VLM/"bank-v3")
    cmd.add_argument("--strong-bank", type=Path, default=VLM/"bank-strong")
    cmd.add_argument("--masks", type=Path, default=Path(os.getenv("LATIM_REGISTRATION_DIR", Path.home() / "registration")).expanduser() / "archives_anciens_scripts/masques")
    cmd.add_argument("--manifest", type=Path)
    cmd.add_argument("--companion", type=Path)
    cmd.add_argument("--cases", nargs="+", type=int, choices=range(1,11))
    cmd.add_argument("--models", nargs="+", choices=VISUAL_SHAPES,
                     default=[m for m in VISUAL_SHAPES if m != "qwen4"])
    cmd.add_argument("--tasks", nargs="+", choices=("alignment","folds"))
    cmd.add_argument("--regimes", nargs="+", choices=("controlled","vlm_native"))
    cmd.add_argument("--stages", nargs="+")
    cmd.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    cmd.add_argument("--reservation", type=Path)
    cmd.add_argument("--shared-gpu", action="store_true", help="Mode vision partagé, pour un créneau convenu en parallèle")
    cmd.add_argument("--limit-panels", type=int)
    cmd.add_argument("--profile-panels", type=int, default=8)
    cmd.add_argument("--allow-partial", action="store_true")
    cmd.add_argument("--skip-pixel-heads", action="store_true")
    cmd.add_argument("--dry-run", action="store_true")
    cmd.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    cmd.add_argument("--phase", choices=("smoke","profile","extract"), help=argparse.SUPPRESS)
    return cmd


def main(argv=None):
    os.umask(0o077)
    cmd = parser()
    args = cmd.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.report_name):
        cmd.error("--report-name demande un nom de dossier simple")
    if args.shared_gpu and (args.device != "cuda" or args.action not in {"smoke","profile","extract","run","_worker"}):
        cmd.error("--shared-gpu s'applique aux étapes visuelles CUDA")
    config = read_json(args.config)
    validate_config(config)
    args.models = list(dict.fromkeys(args.models))
    for stage in args.stages or ():
        if stage not in DECLARED_STAGES and not re.fullmatch(r"deepstack-\d+", stage):
            cmd.error(f"Étape visuelle inconnue {stage}")
    if (args.limit_panels is not None and args.limit_panels < 1) or args.profile_panels < 1:
        cmd.error("Les limites de panneaux doivent être positives")
    if args.action == "_worker":
        worker(args, config)
        return 0
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.action == "run" and args.limit_panels is not None:
        cmd.error("Utiliser profile ou extract pour une exécution bornée en panneaux")
    with output_lock(args.output):
        if args.action == "run":
            result = full_run(args, config)
        elif args.action == "build-manifest":
            examples, _ = load(args, config, prepare=True)
            result = dict(examples=len(examples), cases=len({e["case"] for e in examples}))
        elif args.action == "smoke":
            with hold_reservation(args, inherit=True) as (deadline, fd):
                result = {}
                for model in args.models:
                    check_deadline(deadline)
                    if args.shared_gpu:
                        rc, log = run_worker(args, model, "smoke", args.reservation, fd)
                        if rc:
                            print(f"{model} · voir {log}", file=sys.stderr)
                            return rc
                        result[model] = read_json(args.output/"smoke"/args.device/f"{model}.json")
                    else:
                        result[model] = proof(args, model)
        else:
            examples, stamps = load(args, config)
            if args.action == "plan":
                planned, pilot, audit, exact = panel_schedule(examples, config)
                result = dict(examples=len(examples), unique_panels=len(planned), pilot=len(pilot),
                              dense_audit=len(audit), exact_projection=len(exact), models=args.models)
            elif args.action == "validate":
                result = audit_dataset(args.output/"dataset",examples,config)
                write_json(args.output/"dataset-audit.json",result)
            elif args.action in {"profile","extract"}:
                result = {}
                if args.action == "profile" and args.limit_panels is None:
                    args.limit_panels = args.profile_panels
                with hold_reservation(args, inherit=True) as (_, fd):
                    for model in args.models:
                        rc, log = run_worker(args, model, args.action, args.reservation if fd else None,
                                             fd, args.limit_panels)
                        result[model] = dict(exit_code=rc, log=log.name)
                        if args.shared_gpu and rc == SHARED_GPU_PAUSED:
                            break
            elif args.action == "score":
                from scripts.mechanistic.scoring import score_model
                result = {m: score_model(examples,args.output/"dataset",args.output/"features",m,
                                         args.output/"scoring",config,digest(stamps),args.allow_partial) for m in args.models}
            elif args.action == "evaluate":
                from scripts.mechanistic.analyze import evaluate_model
                result = {m: evaluate_model(examples,args.output/"scoring"/m,args.output/"evaluation"/m,
                                            config,stamps,args.stages) for m in args.models}
            elif args.action == "pixel-heads":
                from scripts.mechanistic.pixel_heads import pixel_heads
                pixels = pixel_heads(args.output/"baselines-pixels",args.output/"dataset",examples,config)
                result = {k: pixels[k] for k in ("resolution", "torch", "cnn_import_error")}
            else:
                result = report_run(args, config, examples, args.models)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(bool(result.get("remaining_models") or
                    (args.action in {"profile","extract"} and any(r["exit_code"] for r in result.values()))))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SharedVRAMPressure as error:
        print(str(error), file=sys.stderr, flush=True)
        raise SystemExit(SHARED_GPU_PAUSED)
