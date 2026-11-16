"""Plan d'une campagne de tests : quels (rendu, prompt, modèle) vont tourner, et combien de temps.

    uv run python plan.py --split val --styles mri3_gray mri3_brain mri3_rgb3

Pour chaque rendu, on prend les prompts compatibles (PROMPT_STYLES dans config.py) et les
modèles de MODELS. On compte les images déjà jugées dans results/judgements.csv (elles seront
sautées) et on estime la durée du reste à partir des temps de réponse déjà mesurés pour ce
modèle et ce rendu. Rien n'est lancé : c'est run_tests.sh qui lance.
"""

import argparse
import csv
from collections import defaultdict

import config
from benchmark import already_done, prompt_style_problem
from vlm_manager import full_name, get_client, installed_models

SYNTHESIS_TESTBENCH_DIR = config.SYNTHESIS_DIR / "sct_generation" / "work" / "testbench"

# Quand un modèle n'a encore jamais tourné sur un rendu : temps par image estimé à partir de
# son temps sur gray, multiplié par ce facteur (images plus grandes ou plus nombreuses).
STYLE_FACTOR = {"gray": 1.0, "brain": 1.0, "rgb3": 1.5, "mri_sct": 1.5, "sct3": 2.0,
                "mri3_gray": 2.0, "mri3_brain": 2.0, "mri3_rgb3": 2.5}
UNKNOWN_MODEL_S = 1.0          # modèle jamais mesuré (ex. WeVisOne-VL) : 1 s par image sur gray
STACKED_STYLES = {"sct3", "mri3_gray", "mri3_brain", "mri3_rgb3"}   # une image par sCT, pas par coupe


def prompts_for(style):
    """Prompts qui vont avec ce rendu."""
    return [prompt for prompt in config.PROMPTS if prompt_style_problem(prompt, {style}) is None]


def style_of(item_id, styles):
    for style in sorted(styles, key=len, reverse=True):
        if item_id.endswith("_" + style):
            return style
    return None


def read_items(split, style, testbench_dir):
    """item_id du banc d'essai s'il existe déjà, sinon None (il sera construit par run_all.sh)."""
    path = testbench_dir / split / style / "testbench.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return [row["item_id"] for row in csv.DictReader(f)]


def measured_latencies(results_csv, styles):
    """Temps de réponse moyen (s) par (modèle, rendu), sur les jugements réussis."""
    sums = defaultdict(lambda: [0.0, 0])
    if results_csv.exists():
        with open(results_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                style = style_of(row["item_id"], styles)
                if style and not row["error"] and row["latency_s"]:
                    total = sums[(row["model"], style)]
                    total[0] += float(row["latency_s"])
                    total[1] += 1
    return {key: total / n for key, (total, n) in sums.items() if n}


def per_image_s(model, style, latencies):
    if (model, style) in latencies:
        return latencies[(model, style)]
    gray = latencies.get((model, "gray"), UNKNOWN_MODEL_S)
    return gray * STYLE_FACTOR.get(style, 1.5)


def duration(seconds):
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d}" if minutes >= 60 else f"{minutes} min"


def main():
    parser = argparse.ArgumentParser(description="Afficher ce que va lancer run_tests.sh, avec une estimation de durée.")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--styles", nargs="+", default=["mri3_gray", "mri3_brain", "mri3_rgb3"])
    parser.add_argument("--models", nargs="+", default=config.MODELS)
    parser.add_argument("--testbench-dir", default=SYNTHESIS_TESTBENCH_DIR, type=lambda p: __import__("pathlib").Path(p))
    args = parser.parse_args()

    models = [full_name(model) for model in args.models]
    done = already_done(config.DEFAULT_RESULTS_CSV)
    latencies = measured_latencies(config.DEFAULT_RESULTS_CSV, args.styles + list(STYLE_FACTOR))
    try:
        installed = set(installed_models(get_client()))
    except Exception:
        installed = None  # serveur Ollama injoignable (par ex. sur le PC) : on ne vérifie pas

    reference = read_items(args.split, "gray", args.testbench_dir)
    n_slices = len(reference) if reference else 810

    print(f"Campagne sur {args.split} · {len(models)} modèles · rendus : {', '.join(args.styles)}\n")
    print(f"{'Rendu':<10} {'Prompt':<19} {'Images':>6} {'À faire':>8} {'Durée':>8}   détail par modèle (à faire)")
    total_s, total_todo, by_model = 0.0, 0, defaultdict(float)
    for style in args.styles:
        items = read_items(args.split, style, args.testbench_dir)
        n_items = len(items) if items is not None else (n_slices // 3 if style in STACKED_STYLES else n_slices)
        for prompt in prompts_for(style):
            line_s, line_todo, detail = 0.0, 0, []
            for model in models:
                todo = (n_items if items is None
                        else sum((model, prompt, item) not in done for item in items))
                seconds = todo * per_image_s(model, style, latencies)
                line_s += seconds
                line_todo += todo
                by_model[model] += seconds
                if todo:
                    detail.append(f"{model.split('/')[-1].split(':')[0]} {todo}")
            total_s += line_s
            total_todo += line_todo
            status = duration(line_s) if line_todo else "fait"
            print(f"{style:<10} {prompt:<19} {n_items:>6} {line_todo:>8} {status:>8}   {', '.join(detail)}")
        if items is None:
            print(f"{'':<10} (banc d'essai {style} pas encore construit : {n_items} images estimées)")

    print(f"\nTotal : {total_todo} jugements, environ {duration(total_s)} de calcul.")
    print("Par modèle : " + " · ".join(f"{model} {duration(s)}" for model, s in by_model.items() if s))
    if installed is not None:
        missing = [model for model in models if model not in installed]
        if missing:
            print(f"Pas encore installés (téléchargés au début par run_tests.sh) : {', '.join(missing)}")
    print("\nDurées estimées d'après les temps déjà mesurés ; un modèle jamais mesuré compte "
          f"{UNKNOWN_MODEL_S:.0f} s par image. Les nouveaux essais en cas d'erreur ne sont pas comptés.")


if __name__ == "__main__":
    main()
