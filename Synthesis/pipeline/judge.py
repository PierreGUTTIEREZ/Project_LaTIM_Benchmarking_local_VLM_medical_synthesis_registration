"""Faire juger un sCT par un VLM, à partir de plusieurs images envoyées dans le même message.

Le message contient, dans l'ordre : la description des images (« Image 1: MRI, lower slice. »...),
la consigne, puis les images elles-mêmes, dans l'ordre décrit. Le VLM renvoie une explication
courte puis une note de 0 à 100. Le format de la réponse est imposé par un schéma JSON passé à
Ollama (paramètre `format`) : l'explication vient avant la note, et la réponse est toujours un
JSON valide.

Certains modèles échouent quand même de temps en temps : réponse coupée au plafond de tokens
(boucle, ou réflexion trop longue) ou erreur 500 d'Ollama « token repeat limit reached ».
judge_with_retries() retente alors avec les réglages de RETRY_STRATEGIES (config.py).

Test rapide sur un sCT du banc d'essai (première ligne, ou --item) :

    uv run python judge.py qwen3.8:27b ../sct_generation/work/testbench_v2/val/cerveau/testbench.csv
    uv run python judge.py qwen3.8:27b <testbench.csv> --item 1BA001_fedsynth-li_cerveau --prompt checklist_v1
"""

import argparse
import csv
import time
from pathlib import Path

import ollama
from pydantic import BaseModel, Field

import config
from vlm_manager import check_server, full_name, get_client, loaded_models, model_profile, unload_model


class Judgement(BaseModel):
    """Réponse attendue du VLM. L'ordre des champs est celui de la réponse : l'explication d'abord."""

    assessment: str
    score: int = Field(ge=0, le=100)


def token_budget(model, profile=None):
    """Plafond de tokens d'un modèle : plus haut pour ceux qui réfléchissent avant de répondre."""
    if model in config.NUM_PREDICT_BY_MODEL:
        return config.NUM_PREDICT_BY_MODEL[model]
    if profile and profile.get("thinking"):
        return config.NUM_PREDICT_THINKING
    return config.NUM_PREDICT


def context_size(model):
    return config.NUM_CTX_BY_MODEL.get(model, config.NUM_CTX)


def describe_images(labels):
    """« You are given 6 images of the same patient's head, in this order: Image 1: ... »."""
    lines = [f"Image {i}: {label}." for i, label in enumerate(labels, start=1)]
    return (f"You are given {len(labels)} images of the same patient's head, in this order:\n"
            + "\n".join(lines) + "\n\n")


def build_prompt(labels, prompt_name):
    return describe_images(labels) + config.PROMPTS[prompt_name]


def judge_images(client, model, image_paths, prompt, num_predict=None, strategy=None, can_think=False):
    """Demande à `model` de juger les images ; renvoie {score, assessment, latency_s, tokens, thinking_chars}.

    `strategy` (un élément de RETRY_STRATEGIES) ajoute un message système, change des options
    ou coupe la réflexion ; sans elle, c'est le protocole de base (température 0, consigne seule).
    Le modèle doit déjà être chargé (voir vlm_manager.load_model), sinon la latence mesurée
    inclut le temps de chargement.
    """
    strategy = strategy or {}
    num_predict = num_predict or config.NUM_PREDICT
    options = {"temperature": config.TEMPERATURE, "seed": config.SEED, "num_predict": num_predict,
               "num_ctx": context_size(model)}
    options.update(strategy.get("options", {}))

    messages = []
    if strategy.get("system"):
        messages.append({"role": "system", "content": strategy["system"]})
    messages.append({"role": "user", "content": prompt, "images": [str(path) for path in image_paths]})

    # Couper la réflexion n'a de sens que pour un modèle qui en a une.
    extra = {}
    if can_think and strategy.get("think") is not None:
        extra["think"] = strategy["think"]

    start = time.perf_counter()
    response = client.chat(
        model=model,
        messages=messages,
        format=Judgement.model_json_schema(),
        options=options,
        keep_alive=-1,  # sans ça, Ollama remettrait le délai de déchargement à 5 minutes
        **extra,
    )
    latency_s = time.perf_counter() - start
    thinking = response.message.thinking or ""
    content = response.message.content or ""

    if response.done_reason == "length":
        during = " pendant la réflexion" if thinking and not content.strip() else ""
        raise ValueError(f"réponse coupée après {num_predict} tokens{during} (voir NUM_PREDICT dans config.py)")
    judgement = Judgement.model_validate_json(content)
    if not judgement.assessment.strip():
        raise ValueError("explication vide")
    return {
        "score": judgement.score,
        "assessment": " ".join(judgement.assessment.split()),
        "latency_s": round(latency_s, 2),
        "tokens": response.eval_count,
        "prompt_tokens": response.prompt_eval_count,
        "thinking_chars": len(thinking),
    }


def judge_with_retries(client, model, image_paths, prompt, num_predict=None, can_think=False):
    """Juge les images ; en cas d'échec, retente avec RETRY_STRATEGIES.

    Renvoie (résultat ou None, numéro du dernier essai, liste des erreurs rencontrées).
    """
    strategies = [None, *config.RETRY_STRATEGIES][: max(1, config.MAX_ATTEMPTS)]
    errors = []
    for attempt, strategy in enumerate(strategies, start=1):
        try:
            result = judge_images(client, model, image_paths, prompt, num_predict, strategy, can_think)
            return result, attempt, errors
        except Exception as error:  # Ctrl+C (KeyboardInterrupt) n'est pas attrapé : il arrête tout
            errors.append(f"{type(error).__name__}: {error}")
            if isinstance(error, (ollama.ResponseError, ConnectionError)) and attempt < len(strategies):
                time.sleep(config.RETRY_PAUSE_S)
    return None, len(strategies), errors


def read_item(testbench_csv, item_id=None):
    """Une ligne du banc d'essai (la première, ou celle de `item_id`), avec ses images résolues."""
    testbench_csv = Path(testbench_csv)
    with open(testbench_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if item_id is None or row["item_id"] == item_id:
                paths = [testbench_csv.parent / p for p in row["image_paths"].split("|")]
                return row, paths, row["image_labels"].split("|")
    raise SystemExit(f"{item_id} absent de {testbench_csv}")


def main():
    parser = argparse.ArgumentParser(description="Faire juger un seul sCT du banc d'essai par un VLM.")
    parser.add_argument("model", help="ex. qwen3.8:27b")
    parser.add_argument("testbench", help="testbench.csv produit par make_testbench.py")
    parser.add_argument("--item", help="item_id à juger (par défaut : la première ligne)")
    parser.add_argument("--prompt", default=config.PHASE1_PROMPT, choices=config.PROMPTS)
    parser.add_argument("--show-prompt", action="store_true", help="afficher le message envoyé")
    args = parser.parse_args()

    row, paths, labels = read_item(args.testbench, args.item)
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"Image introuvable : {missing[0]}")
    prompt = build_prompt(labels, args.prompt)
    if args.show_prompt:
        print(prompt + "\n")

    model = full_name(args.model)
    client = get_client()
    check_server(client)
    was_loaded = model in loaded_models(client)
    profile = model_profile(client, model)

    print(f"{row['item_id']} : {len(paths)} images, MAE des coupes {float(row['mae_hu_slice']):.0f} HU "
          f"(le modèle ne la voit pas)")
    result, attempt, errors = judge_with_retries(
        client, model, paths, prompt, token_budget(model, profile), profile["thinking"])
    for error in errors:
        print(f"Erreur : {error}")
    if result:
        print(f"Note        : {result['score']}/100 (essai {attempt})")
        print(f"Explication : {result['assessment']}")
        print(f"Temps       : {result['latency_s']} s (chargement compris s'il n'était pas en mémoire)")
        print(f"Tokens      : {result['prompt_tokens']} lus (images comprises), {result['tokens']} générés, "
              f"réflexion de {result['thinking_chars']} caractères")

    # Pour un simple test, on rend le GPU partagé dans l'état où on l'a trouvé.
    if not was_loaded:
        unload_model(client, model)


if __name__ == "__main__":
    main()
