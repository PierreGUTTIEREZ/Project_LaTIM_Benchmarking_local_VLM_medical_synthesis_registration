"""Banc d'essai : chaque VLM juge chaque sCT, avec chaque consigne, et tout est enregistré dans un CSV.

Pour chaque modèle : on le charge une seule fois, on lui fait juger tous les sCT de tous les
bancs d'essai donnés, avec toutes les consignes demandées, puis on le décharge avant de passer
au suivant.

    uv run python benchmark.py --testbench <val/cerveau/testbench.csv> --prompts quality_v1
    uv run python benchmark.py --testbench <val/large/...csv> <val/cerveau/...csv> --phase1
    uv run python benchmark.py --testbench <...> --models qwen3.8:27b --max-patients 2    # essai

Le GPU de latim5090 est partagé : on ne décharge jamais le modèle de quelqu'un d'autre.
Si un autre modèle est en mémoire, un avertissement s'affiche ; Ollama libérera la place
si besoin, mais les temps mesurés peuvent en être faussés.

Le banc d'essai (sct_generation/make_testbench.py) donne pour chaque sCT ses images
(image_paths) et leur description (image_labels). Ses autres colonnes (MAE, PSNR, SSIM...) sont
ignorées ici : le VLM ne doit jamais voir les métriques. On rattache les notes aux métriques
plus tard, dans analyze.py, grâce à item_id.

Le CSV de résultats (results/v2/judgements.csv) est écrit au fur et à mesure. Si le script
s'arrête en route, on le relance avec la même commande et les jugements déjà réussis sont sautés.
Les lignes en erreur sont retentées ; leurs anciennes versions restent dans le fichier et sont
filtrées à l'analyse (colonne `error` non vide).
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import config
from judge import build_prompt, judge_with_retries, token_budget, context_size
from vlm_manager import (
    check_server,
    full_name,
    get_client,
    installed_models,
    load_model,
    loaded_models,
    model_profile,
    pull_model,
    save_profiles,
    unload_model,
)

RESULT_COLUMNS = [
    "model",
    "prompt_name",
    "item_id",
    "display",
    "score",
    "assessment",
    "latency_s",
    "vram_gb",
    "error",
    "timestamp",
    "attempt",         # essai qui a donné la note (1 = protocole de base)
    "tokens",          # tokens générés, réflexion comprise
    "prompt_tokens",   # tokens lus, images comprises
    "thinking_chars",  # longueur de la réflexion cachée (0 si le modèle ne réfléchit pas)
    "retry_errors",    # erreurs des essais ratés, séparées par « | »
    "model_digest",    # empreinte du modèle (voir results/v2/ollama_models.csv)
]


def read_testbench(testbench_csv, phase1_only=False, max_patients=None):
    """Lit un banc d'essai : liste de {item_id, paths, labels, display, patient_id}."""
    testbench_csv = Path(testbench_csv)
    if not testbench_csv.exists():
        raise SystemExit(f"{testbench_csv} introuvable : lancer d'abord make_testbench.py.")
    with open(testbench_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if phase1_only:
        rows = [row for row in rows if row.get("phase1") == "1"]
    if max_patients:
        keep = list(dict.fromkeys(row["patient_id"] for row in rows))[:max_patients]
        rows = [row for row in rows if row["patient_id"] in keep]

    items, missing = [], []
    for row in rows:
        paths = [testbench_csv.parent / p for p in row["image_paths"].split("|")]
        missing += [p for p in paths if not p.exists()]
        items.append({"item_id": row["item_id"], "paths": paths, "labels": row["image_labels"].split("|"),
                      "display": row["display"], "patient_id": row["patient_id"]})
    # Mieux vaut s'en rendre compte tout de suite qu'au bout de deux jours de benchmark.
    if missing:
        raise SystemExit(f"{len(missing)} image(s) introuvable(s), par exemple : {missing[0]}")
    return items


def already_done(results_csv):
    """Ensemble des (model, prompt_name, item_id) déjà jugés sans erreur et avec une explication."""
    if not results_csv.exists():
        return set()
    with open(results_csv, newline="", encoding="utf-8") as f:
        return {
            (row["model"], row["prompt_name"], row["item_id"])
            for row in csv.DictReader(f)
            if not row["error"] and (row.get("assessment") or "").strip()
        }


def append_result(results_csv, row):
    """Ajoute une ligne au CSV de résultats (et l'en-tête si le fichier est nouveau)."""
    is_new_file = not results_csv.exists()
    with open(results_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)


def run_model(client, model, work, results_csv):
    """Charge un modèle, lui fait juger tout ce qui reste à faire ({consigne: [sCT]}), puis le décharge."""
    others = [name for name in loaded_models(client) if name != model]
    if others:
        print(f"  Attention : {', '.join(others)} déjà en mémoire (quelqu'un l'utilise peut-être).")

    profile = model_profile(client, model)
    save_profiles([profile])
    if profile["capabilities"] and "vision" not in profile["capabilities"].split():
        raise RuntimeError(f"Ollama ne voit pas de capacité « vision » pour {model} "
                           f"(capacités : {profile['capabilities']}) : il ne pourrait pas lire les images.")
    budget = token_budget(model, profile)
    load_time, vram_gb = load_model(client, model, context_size(model))
    print(f"{model} chargé en {load_time:.1f} s ({vram_gb:.1f} Go de VRAM), "
          f"{profile['parameter_size'] or '?'} paramètres, réflexion : {'oui' if profile['thinking'] else 'non'}, "
          f"plafond {budget} tokens, contexte {context_size(model)}.")

    counts = {"premier essai": 0, "après nouvel essai": 0, "en échec": 0}
    total = sum(len(items) for items in work.values())
    done = 0
    try:
        for prompt_name, items in work.items():
            for item in items:
                done += 1
                row = {
                    "model": model,
                    "prompt_name": prompt_name,
                    "item_id": item["item_id"],
                    "display": item["display"],
                    "vram_gb": round(vram_gb, 2),
                    "error": "",
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "model_digest": profile["digest"][:12],
                }
                # Un sCT qui pose problème ne doit pas arrêter tout le banc : on le retente, puis
                # on note l'erreur et on passe au suivant.
                prompt = build_prompt(item["labels"], prompt_name)
                result, attempt, errors = judge_with_retries(
                    client, model, item["paths"], prompt, budget, profile["thinking"])
                row["attempt"] = attempt
                row["retry_errors"] = " | ".join(errors)
                if result:
                    row.update(result)
                    counts["premier essai" if attempt == 1 else "après nouvel essai"] += 1
                    status = f"note {row['score']:3d}  ({row['latency_s']} s)" + (f"  essai {attempt}" if attempt > 1 else "")
                else:
                    row["error"] = errors[-1]
                    counts["en échec"] += 1
                    status = f"ERREUR après {attempt} essais : {row['error']}"
                append_result(results_csv, row)
                print(f"  [{done}/{total}] {prompt_name} {item['item_id']} : {status}", flush=True)
    finally:
        # Exécuté même après un Ctrl+C, pour ne pas laisser la VRAM occupée.
        unload_model(client, model)
        print(f"{model} déchargé. Jugements : " + ", ".join(f"{n} {label}" for label, n in counts.items()) + "\n")


def run_benchmark(items, models, prompts, results_csv, pull_missing):
    client = get_client()
    check_server(client)

    results_csv.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(results_csv)
    installed = installed_models(client)

    displays = sorted({item["display"] for item in items})
    patients = len({item["patient_id"] for item in items})
    print(f"{len(items)} sCT ({patients} patients, affichages : {', '.join(displays)}), "
          f"{len(models)} modèles, consignes : {', '.join(prompts)}.")
    print(f"Résultats : {results_csv}\n")

    failed = []
    for model in models:
        model = full_name(model)
        work = {prompt: [item for item in items if (model, prompt, item["item_id"]) not in done]
                for prompt in prompts}
        work = {prompt: todo for prompt, todo in work.items() if todo}
        if not work:
            print(f"{model} : tout est déjà jugé.\n")
            continue
        if model not in installed and not pull_missing:
            print(f"{model} n'est pas installé, on passe (relancer avec --pull pour le télécharger).\n")
            failed.append(model)
            continue

        # Un modèle qui ne se télécharge pas ou ne se charge pas (nom inconnu, pas assez de
        # VRAM...) ne doit pas empêcher de tester les suivants. Ctrl+C arrête tout, lui.
        try:
            if model not in installed:
                pull_model(client, model)
            run_model(client, model, work, results_csv)
        except Exception as error:
            failed.append(model)
            print(f"{model} : ERREUR {type(error).__name__}: {error}\nOn passe au modèle suivant.\n")

    if failed:
        print(f"Modèles en échec ou absents : {', '.join(failed)}. Relancer la même commande pour réessayer.")
    print("Benchmark terminé.")


def main():
    parser = argparse.ArgumentParser(description="Faire juger les sCT du banc d'essai par plusieurs VLM.")
    parser.add_argument("--testbench", nargs="+", required=True, help="un ou plusieurs testbench.csv")
    parser.add_argument("--models", nargs="+", default=config.MODELS, help="modèles à évaluer")
    parser.add_argument("--prompts", nargs="+", default=[config.PHASE1_PROMPT], choices=config.PROMPTS)
    parser.add_argument("--output", default=config.DEFAULT_RESULTS_CSV, help="CSV de résultats")
    parser.add_argument("--phase1", action="store_true", help="seulement les patients de la phase 1")
    parser.add_argument("--max-patients", type=int, help="seulement les N premiers patients (essai)")
    parser.add_argument("--pull", action="store_true", help="télécharger les modèles pas encore installés")
    args = parser.parse_args()

    items = [item for path in args.testbench for item in read_testbench(path, args.phase1, args.max_patients)]
    if not items:
        raise SystemExit("Aucun sCT à juger dans ces bancs d'essai.")
    run_benchmark(items, args.models, args.prompts, Path(args.output), args.pull)


if __name__ == "__main__":
    main()
