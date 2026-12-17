"""Pilote, choix du rendu sur le pilote, puis benchmark verrouillé et reprenable."""

import argparse
import threading
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

from common import bind_run, config, digest, read_json, sha256, write_json
from gpu import check_deadline, compute_processes, gpu_memory, gpu_session
from judges import PROMPTS, OllamaJudge, TencentJudge, api, validate


def measure(judge, path, prompt):
    samples, stop = [], threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                memory, activity = gpu_memory()
                samples.append([time.monotonic(), memory, activity])
            except (OSError, ValueError):
                pass
            stop.wait(0.25)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    started = time.monotonic()
    try:
        raw, response = judge.judge(path, prompt)
        record = {"raw": raw, "response": response, "status": "ok"}
        try:
            record["judgment"] = validate(raw)
        except (ValueError, TypeError) as error:
            record.update(status="invalid_json", error=str(error))
    except urllib.error.HTTPError as error:
        record = {
            "status": "http_error",
            "error": str(error),
            "raw": error.read().decode(errors="replace"),
        }
    except (TimeoutError, urllib.error.URLError) as error:
        record = {"status": "transport_error", "error": str(error), "raw": None}
    except RuntimeError as error:
        record = {"status": "inference_error", "error": str(error), "raw": None}
    finally:
        elapsed = time.monotonic() - started
        stop.set()
        thread.join(timeout=2)
    record.update(
        latency_client_seconds=elapsed,
        vram_samples=samples,
        vram_board_peak_mib=max((s[1] for s in samples), default=None),
        vram_method="nvidia-smi total board memory, sampled every 250 ms; includes graphics",
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    return record


def freeze(pilot, renders, models, out, layout=None):
    run = read_json(Path(pilot) / "run.json")
    if run["stage"] != "pilot":
        raise ValueError("Un pilote est nécessaire avant de figer")
    if run["config"] != config() or run["prompts"] != PROMPTS:
        raise ValueError("Configuration ou prompts différents du pilote validé")
    if read_json(Path(pilot) / "status.json")["status"] != "complete":
        raise ValueError("Le pilote doit être terminé")
    if set(run["selected_models"]) != set(config()["models"]):
        raise ValueError("Essayer tous les modèles retenus avant de figer")
    if read_json(models) != run["models"]:
        raise ValueError("Les métadonnées modèles ont changé depuis le pilote")
    rows = [read_json(p) for p in Path(pilot).glob("responses/*.json")]
    if not rows or any(r["input"]["split"] != "pilot" for r in rows):
        raise ValueError("Pilote vide ou contaminé par un patient hors pilote")
    capabilities = {}
    for model in run["selected_models"]:
        attempts = [r for r in rows if r["model"] == model]
        error_path = Path(pilot) / f"model_error_{digest(model)[:12]}.json"
        load_failed = error_path.exists() and read_json(error_path)["status"] == "load_error"
        if len(attempts) != len(run["inputs"]) and not (load_failed and not attempts):
            raise ValueError(f"Pilote incomplet pour {model}")
        valid = sum(r["status"] == "ok" for r in attempts)
        capabilities[model] = {
            "valid": valid,
            "attempts": len(attempts),
            "load_error": read_json(error_path) if error_path.exists() else None,
        }
    # Les modèles incapables de produire des jugements sont décrits, sans scores inventés.
    rates = {}
    for candidate in ["axial", "multiplanar"]:
        subset = [r for r in rows if r["input"]["layout"] == candidate]
        rates[candidate] = sum(r["status"] == "ok" for r in subset) / max(1, len(subset))
    explicit_layout = layout is not None
    if layout is None:
        layout = max(["multiplanar", "axial"], key=lambda name: rates[name])
    if layout not in ["axial", "multiplanar"]:
        raise ValueError("Rendu inconnu")
    for condition in PROMPTS:
        patients = {
            r["input"]["patient"]
            for r in rows
            if r["status"] == "ok" and r["input"]["condition"] == condition
        }
        if patients != set(config()["splits"]["pilot"]):
            raise ValueError(f"Au moins un jugement valide par patient pilote requis : {condition}")
    frozen = {
        "config": config(),
        "prompts": PROMPTS,
        "layout": layout,
        "pilot_run": run,
        "pilot_responses_sha256": {
            p.name: sha256(p) for p in sorted(Path(pilot).glob("responses/*.json"))
        },
        "pilot_valid_rates": rates,
        "models": read_json(models),
        "active_models": [m for m, record in capabilities.items() if record["valid"] > 0],
        "pilot_capabilities": capabilities,
        "renders_manifest_sha256": sha256(Path(renders) / "manifest.json"),
        "selection_rule": ("explicit pilot-control choice: " + layout + "; no test score used")
        if explicit_layout
        else "highest JSON validity; tie -> multiplanar; no test score used",
    }
    if Path(out).exists() and read_json(out) != frozen:
        raise ValueError("Protocole déjà figé : utiliser un nouveau fichier")
    write_json(out, frozen)
    print(f"Rendu figé : {layout}. Inspecter les raisons et les contrôles dans le rapport pilote.")


def run_benchmark(args):
    cfg = config()
    frozen = read_json(args.frozen) if args.stage == "final" else None
    if frozen and (frozen["config"] != cfg or frozen["prompts"] != PROMPTS):
        raise ValueError("Configuration ou prompts modifiés après le pilote")
    model_info = frozen["models"] if frozen else read_json(args.models)
    manifest = read_json(args.renders / "manifest.json")
    if frozen and sha256(args.renders / "manifest.json") != frozen["renders_manifest_sha256"]:
        raise ValueError("Les entrées ont changé depuis le pilote")
    rows = [
        r
        for r in manifest
        if r["split"] in (["pilot"] if args.stage == "pilot" else ["train", "validation", "test"])
    ]
    if args.stage == "pilot":
        rows = [r for r in rows if r["variant"] in ["identity", "rigid_control", "bspline", "fold"]]
    else:
        rows = [r for r in rows if r["layout"] == frozen["layout"]]
    selected_models = args.only or (frozen["active_models"] if frozen else cfg["models"])
    if frozen and set(selected_models) - set(frozen["active_models"]):
        raise ValueError("Modèle non exploitable lors du pilote")
    if not rows:
        raise ValueError("Aucune entrée : préparer la banque et les rendus")
    run_id = bind_run(
        args.out,
        {
            "stage": args.stage,
            "config": cfg,
            "models": model_info,
            "selected_models": selected_models,
            "inputs": rows,
            "prompts": PROMPTS,
            "frozen": frozen,
        },
    )
    with gpu_session(args.reservation, scope=args.stage) as end:
        tags = {item["name"]: item["digest"] for item in api("tags")["models"]}
        for model in selected_models:
            metadata = model_info["models"][model]
            check_deadline(end)
            if metadata["engine"] == "ollama":
                if tags.get(model) != metadata.get("digest"):
                    raise ValueError(f"Modèle absent ou digest changé : {model}")
                judge = OllamaJudge(model, cfg["ollama"])
            else:
                if not metadata.get("snapshot"):
                    raise ValueError("Télécharger le snapshot Tencent avant le pilote")
                for name, checksum in metadata["files_sha256"].items():
                    if sha256(Path(metadata["snapshot"]) / name) != checksum:
                        raise ValueError("Poids Tencent modifiés")
                try:
                    judge = TencentJudge(metadata["snapshot"])
                except (RuntimeError, ValueError, ImportError) as error:
                    write_json(
                        args.out / f"model_error_{digest(model)[:12]}.json",
                        {"model": model, "status": "load_error", "error": str(error)},
                    )
                    continue
            model_id = digest(model)[:12]
            previous_error = args.out / f"model_error_{model_id}.json"
            if previous_error.exists():
                write_json(
                    previous_error,
                    {**read_json(previous_error), "status": "load_succeeded_on_resume"},
                )
            # Échauffement séparé des mesures, refait à chaque reprise/chargement.
            try:
                check_deadline(end)
                warmup = measure(
                    judge, args.renders / rows[0]["image"], PROMPTS[rows[0]["condition"]]
                )
                write_json(args.out / f"warmup_{model_id}_{time.time_ns()}.json", warmup)
                if warmup["status"] == "transport_error":
                    raise urllib.error.URLError(warmup["error"])
                if warmup["status"] == "inference_error":
                    raise RuntimeError(warmup["error"])
                for item in rows:
                    path = args.renders / item["image"]
                    if sha256(path) != item["sha256"]:
                        raise ValueError(f"Image modifiée : {path}")
                    repeats = 1 if args.stage == "pilot" else cfg["repeats"]
                    for repeat in range(repeats):
                        output = args.out / "responses" / f"{model_id}_{item['id']}_r{repeat}.json"
                        if output.exists():
                            old = read_json(output)
                            if (
                                old["run_id"] != run_id
                                or old["input"] != item
                                or old["model"] != model
                                or old["repeat"] != repeat
                            ):
                                raise ValueError("Réponse d'une autre campagne")
                            if old["status"] == "ok" and validate(old["raw"]) != old["judgment"]:
                                raise ValueError("Réponse mise en cache altérée")
                            continue
                        check_deadline(end)
                        if compute_processes(allow_ours=True):
                            raise RuntimeError(
                                "Autre processus de calcul détecté : arrêt du pilote"
                            )
                        result = measure(judge, path, PROMPTS[item["condition"]])
                        result.update(
                            model=model,
                            input=item,
                            repeat=repeat,
                            attempt=1,
                            run_id=run_id,
                            placement=api("ps") if metadata["engine"] == "ollama" else None,
                        )
                        write_json(output, result)
                        if result["status"] == "transport_error":
                            raise urllib.error.URLError(result["error"])
                        if result["status"] == "inference_error":
                            raise RuntimeError(result["error"])
                        print(f"{model} {item['id']} r{repeat}: {result['status']}", flush=True)
            except (TimeoutError, urllib.error.URLError, KeyboardInterrupt) as error:
                write_json(
                    args.out / "INCIDENT.json",
                    {
                        "error": str(error),
                        "state": "server execution uncertain; check manually before resuming",
                    },
                )
                raise  # Ne pas lancer le modèle suivant dans un état incertain.
            except BaseException:
                judge.close()
                raise
            else:
                judge.close()
    write_json(args.out / "status.json", {"status": "complete"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ["pilot", "final"]:
        p = sub.add_parser(stage)
        p.add_argument("--renders", type=Path, required=True)
        p.add_argument("--models", type=Path, required=stage == "pilot")
        p.add_argument("--frozen", type=Path, required=stage == "final")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--reservation", type=Path, required=True)
        p.add_argument("--only", nargs="+")
    p = sub.add_parser("freeze")
    for name in ["pilot", "renders", "models", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--layout", choices=["axial", "multiplanar"])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.pilot, args.renders, args.models, args.out, args.layout)
    else:
        if (args.out / "INCIDENT.json").exists():
            raise RuntimeError("Incident GPU à examiner avant reprise")
        run_benchmark(args)
