"""Verify the response matrix and produce a Markdown report without raw responses."""

import argparse
import statistics
from datetime import datetime
from pathlib import Path

from common import digest, read_json, sha256
from judges import validate

MODELS = {"medgemma15": "MedGemma 1.5 4B Q8_0", "qwen": "Qwen3.8 27B", "tencent": "Tencent WeVisOne-VL-4B"}
FORMATS = ("mosaic3", "axial16", "axial16_shuffled")


def mean(values):
    values = list(values)
    return f"{statistics.mean(values):.2f} (n={len(values)})" if values else "—"


def read_scores(root, model, rows):
    folder = root / "judgments" / model
    spec_path = folder / "frozen.json"
    spec = read_json(spec_path) if spec_path.exists() else {}
    if spec:
        assert spec["manifest_sha256"] == sha256(root / "manifest.json")
        assert spec["code_sha256"] == sha256(root / "volumetric.py")
    by_id = {r["id"]: r for r in rows}
    data = {}
    for path in folder.glob("*.json"):
        record = read_json(path)
        if "status" not in record or "id" not in record:
            continue
        row = by_id[path.stem]
        assert record["id"] == row["id"] and record["model"] == model
        assert record["spec_sha256"] == digest(spec)
        assert record["status"] in {"ok", "error"}
        if record["status"] == "ok":
            checked = validate(record["raw"])
            assert all(checked[k] == record[k] for k in checked)
        data[(row["patient"], row["format"], row["task"], row["variant"])] = record
    return data, spec


def report(root):
    manifest = read_json(root / "manifest.json")
    rows = manifest["records"]
    assert len(rows) == len({r["id"] for r in rows}) == 320
    input_rows = {(r["patient"], r["format"], r["task"], r["variant"]): r for r in rows}
    assert len(input_rows) == len(rows)
    for key, r in input_rows.items():
        if r["format"] == "axial16":
            shuffled = input_rows[(key[0], "axial16_shuffled", key[2], key[3])]
            assert r["images"] != shuffled["images"] and set(r["images"]) == set(shuffled["images"])
            assert len(set(r["images"])) == len(set(r["z"])) == 16
        assert all(img in manifest["image_sha256"] for img in r["images"])
    assert all(input_rows[(p, "mosaic3", "alignment", "reference")]["tre_mean_mm"] <
               input_rows[(p, "mosaic3", "alignment", "bspline_early")]["tre_mean_mm"]
               for p in range(1, 11))

    lines = [
        "# Recalage DIR-Lab · Évaluation des séries axiales", "",
        "Campagne du 12 novembre 2026 sur la RTX 5090 de `latim5090`. Les cas 1–2 constituent le pilote technique. Les cas 3–10 forment l’extension exploratoire. Le critère principal compare deux recalages conventionnels du même patient. L’étude porte sur les jugements VLM, avec une réponse prévue par entrée.", "",
        "[Protocole de travail](../../PROTOCOLE_VLM_VOLUMIQUE.md)", "",
        "## Couverture et coût", "",
        "| Modèle | Pilote valides/prévus | Extension valides/prévus | Contrôle 3 images valides/prévus | Pic carte (Gio) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    if (root / "campaign.exit").exists():
        exit_code = (root / "campaign.exit").read_text().strip()
        stamps = [datetime.fromisoformat(line) for line in (root / "campaign.log").read_text().splitlines()
                  if line.startswith("2026-11-12T")]
        if len(stamps) >= 2:
            seconds = int((stamps[-1] - stamps[0]).total_seconds())
            minutes, seconds = divmod(seconds, 60)
            lines[4:4] = [f"Campagne principale terminée en **{minutes} min {seconds:02d} s** après la reprise technique. Code de sortie `{exit_code}`.", ""]
    all_scores, specs = {}, {}
    for model, label in MODELS.items():
        data, spec = read_scores(root, model, rows)
        all_scores[model], specs[model] = data, spec
        counts = []
        for select, expected in [(lambda p, f: p <= 2 and f in FORMATS, 60),
                                 (lambda p, f: p > 2 and f in FORMATS, 240),
                                 (lambda p, f: f == "axial3", 20)]:
            subset = [v for (p, f, _, _), v in data.items() if select(p, f)]
            counts.append(f"{sum(r['status'] == 'ok' for r in subset)}/{expected}")
        samples = []
        for path in (root / "judgments" / model).glob("*-gpu-*.csv"):
            for line in path.read_text().splitlines():
                fields = line.split(",")
                if len(fields) == 3 and fields[1].strip().isdigit():
                    samples.append(int(fields[1]))
        peak = f"{max(samples)/1024:.2f}" if samples else "—"
        lines.append(f"| {label} | {' | '.join(counts)} | {peak} |")

    lines.extend(["", "| Modèle | Entrées au pilote (jetons, 1 → 16 images) | Dernière image lue correctement |", "| --- | ---: | ---: |"])
    for model, label in MODELS.items():
        path = root / "judgments" / model / "probe.json"
        if path.exists():
            probe = read_json(path)
            baseline, series = [r["prompt_eval_count"] for r in probe["requests"][:2]]
            lines.append(f"| {label} | {baseline} → {series} | {probe['correct_last_image']}/2 |")
        else:
            lines.append(f"| {label} | — | — |")
    lines.extend(["", "La sonde de lecture est un test comportemental distinct du contrôle d’encodage. Pour Ollama, on vérifie l’augmentation du nombre de jetons et la marge de contexte. Pour Tencent, on compte aussi les grilles image dans le tenseur prétraité."])

    lines.extend(["", "Le pic échantillonné inclut l’affichage. Les latences ci-dessous concernent les réponses valides des cas 3–10 après échauffement.", "",
                  "| Modèle | Format | Latence médiane (s) | Jetons d’entrée (min–max) | Erreurs | Entrées absentes |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for model, data in all_scores.items():
        for f in FORMATS:
            subset = [v for (p, form, _, _), v in data.items() if p > 2 and form == f]
            values = [v["seconds"] for v in subset if v["status"] == "ok"]
            counts = [v["metadata"]["prompt_eval_count"] for v in subset if v["status"] == "ok"]
            if model == "tencent":
                assert all(v["metadata"]["images_encoded"] == (1 if f == "mosaic3" else 16)
                           for v in subset if v["status"] == "ok")
            latency = f"{statistics.median(values):.3f}" if values else "—"
            tokens = f"{min(counts)}–{max(counts)}" if counts else "—"
            lines.append(f"| {MODELS[model]} | `{f}` | {latency} | {tokens} | {len(subset)-len(values)} | {80-len(subset)} |")

    def score(data, p, f, t, v):
        return data.get((p, f, t, v), {}).get("score")

    def compare(data, p, f, t, a, b):
        va, vb = [score(data, p, f, t, v) for v in (a, b)]
        return va - vb if None not in (va, vb) else None

    patients = range(3, 11)
    lines.extend(["", "## Alignement sur les cas 3–10", "",
                  "Les TRE de la référence sont inférieures à celles du B-spline précoce sur les huit patients. Une différence de score positive est donc un classement correct. Une différence nulle est une égalité.", "",
                  "| Modèle | Format | Corrects | Égalités | Inversions | Paires absentes | Écart moyen réf. − B-spline précoce | Écart moyen réf. − sans recalage |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for model, data in all_scores.items():
        for f in (*FORMATS, "axial3"):
            vals = [compare(data, p, f, "alignment", "reference", "bspline_early") for p in patients]
            counts = [sum(v is not None and v > 0 for v in vals), vals.count(0),
                      sum(v is not None and v < 0 for v in vals), vals.count(None)]
            base = [compare(data, p, f, "alignment", "reference", "identity") for p in patients]
            lines.append(f"| {MODELS[model]} | `{f}` | {' | '.join(map(str, counts))} | "
                         f"{mean(v for v in vals if v is not None)} | {mean(v for v in base if v is not None)} |")

    lines.extend(["", "Comparaison appariée des formats. Un classement correct vaut 1, une égalité 0 et une inversion −1. Les changements sont comptés sur les paires disponibles dans les deux formats.", "",
                  "| Modèle | Comparaison | Améliorés | Inchangés | Dégradés | Appariés |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for model, data in all_scores.items():
        for a, b in [("axial16", "mosaic3"), ("axial16", "axial16_shuffled"),
                     ("axial3", "mosaic3"), ("axial16", "axial3")]:
            changes = []
            for p in patients:
                va, vb = [compare(data, p, f, "alignment", "reference", "bspline_early") for f in (a, b)]
                if None not in (va, vb):
                    changes.append(((va > 0) - (va < 0)) - ((vb > 0) - (vb < 0)))
            lines.append(f"| {MODELS[model]} | `{a}` vs `{b}` | {sum(v>0 for v in changes)} | "
                         f"{changes.count(0)} | {sum(v<0 for v in changes)} | {len(changes)} |")

    lines.extend(["", "| Modèle | Format | Notes ≥90 pour TRE ≥5 mm | Écart moyen sans recalage − translation |",
                  "| --- | --- | ---: | ---: |"])
    for model, data in all_scores.items():
        for f in FORMATS:
            bad = [v["score"] for k, v in data.items() if k[0] > 2 and k[1:3] == (f, "alignment")
                   and v["status"] == "ok" and input_rows[k]["tre_mean_mm"] >= 5]
            shifts = [compare(data, p, f, "alignment", "identity", "rigid_control") for p in patients
                      if input_rows[(p, f, "alignment", "rigid_control")]["tre_mean_mm"] >
                      input_rows[(p, f, "alignment", "identity")]["tre_mean_mm"]]
            lines.append(f"| {MODELS[model]} | `{f}` | {sum(x >= 90 for x in bad)}/{len(bad)} | "
                         f"{mean(v for v in shifts if v is not None)} |")

    lines.extend(["", "## Plausibilité et translation", "",
                  "Les différences portent sur les scores du volume seul. La translation peut modifier le contenu visible aux bords. Le taux de plis mesure le champ, tandis que ce contrôle porte sur les artefacts visibles dans l’image.", "",
                  "| Modèle | Format | Plis pénalisés | Sans recalage − plis (points) | Translation − sans recalage (points) |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for model, data in all_scores.items():
        for f in FORMATS:
            gaps = [[compare(data, p, f, "plausibility", a, b) for p in patients] for a, b in
                    [("identity", "fold"), ("rigid_control", "identity")]]
            folds = [v for v in gaps[0] if v is not None]
            lines.append(f"| {MODELS[model]} | `{f}` | {sum(v>0 for v in folds)}/{len(folds)} | " +
                         " | ".join(mean(v for v in g if v is not None) for g in gaps) + " |")

    for model, data in all_scores.items():
        lines.extend(["", f"## Détail par patient · {MODELS[model]}", "",
                      "Chaque cellule de score donne `référence / B-spline précoce`. Les cas 1–2 sont indiqués pour la traçabilité.", "",
                      "| Patient | TRE réf. / B-spline (mm) | Mosaïque 3 | 16 ordonnées | 16 mélangées | 3 images individuelles |",
                      "| --- | --- | --- | --- | --- | --- |"])
        for p in range(1, 11):
            metrics = [input_rows[(p, "mosaic3", "alignment", v)]["tre_mean_mm"] for v in ("reference", "bspline_early")]
            scores = [" / ".join(str(x) if x is not None else "—" for x in
                      (score(data, p, f, "alignment", v) for v in ("reference", "bspline_early")))
                      for f in (*FORMATS, "axial3")]
            lines.append(f"| {p} | {metrics[0]:.2f} / {metrics[1]:.2f} | {' | '.join(scores)} |")

    paired = root / "pairwise-medgemma"
    if (paired / "inputs.json").exists():
        lines.extend(["", "## Essai exploratoire · Comparaison directe pour MedGemma", "",
                      "Les notes indépendantes de MedGemma étaient souvent à égalité. Après ce constat, un essai complémentaire a placé deux superpositions côte à côte sur chacune des 16 coupes. Le même prompt demande de choisir la gauche, la droite ou l’égalité. Chaque patient est présenté deux fois en inversant les côtés. Le choix est correct dans les deux sens quand il suit la référence quelle que soit sa position.", "",
                      "| Patient | Référence à gauche | Référence à droite |", "| --- | --- | --- |"])
        consistent = same_side = complete_pairs = valid_calls = 0
        choices = {0: "gauche", 50: "égalité", 100: "droite"}
        for p in range(1, 11):
            scores = []
            for side in ("left", "right"):
                path = paired / f"case{p:02d}-{side}.json"
                r = read_json(path) if path.exists() else {}
                if r.get("status") == "ok":
                    assert r["patient"] == p and r["reference_side"] == side
                    assert validate(r["raw"])["score"] == r["score"] and r["score"] in choices
                    assert 0 < r["metadata"]["prompt_eval_count"] < 16000
                scores.append(r["score"] if r.get("status") == "ok" else None)
            valid_calls += sum(s is not None for s in scores)
            lines.append(f"| {p} | {choices.get(scores[0], '—')} | {choices.get(scores[1], '—')} |")
            if p > 2 and None not in scores:
                complete_pairs += 1
                consistent += scores == [0, 100]
                same_side += scores[0] == scores[1] and scores[0] in (0, 100)
        lines.extend(["", f"**{valid_calls}/20** réponses valides. Sur les cas 3–10, la référence est choisie dans les deux orientations pour **{consistent}/{complete_pairs}** patients complets. Le même côté est choisi deux fois pour **{same_side}/{complete_pairs}**. Cette comparaison a été ajoutée après observation du benchmark principal.", "",
                      "Reprise depuis le dossier de campagne et sous le verrou GPU avec `python volumetric_pairwise.py \"$PWD\" run` dans le même environnement Python."])

    lines.extend(["", "## Exécution et reproductibilité", "",
                  "Les formats emploient le même prompt au sein de chaque tâche et modèle. Le contrôle ajouté `axial3` réutilise pixel pour pixel les trois panneaux de la mosaïque, fournis comme trois images. Il sépare l’effet de l’empaquetage du passage à une couverture plus dense. Il porte seulement sur l’alignement des deux variantes conventionnelles.", "",
                  "Le dépôt officiel de MedGemma 1.5 a refusé l’accès avec les identifiants disponibles. La campagne a utilisé la conversion publique Unsloth Q8_0, révision `3855f948626b7ae42bccd082757f15078c53e758`, avec projecteur F16. Les deux empreintes des poids chargés par Ollama concordent avec cette révision. Le passage par Ollama et le fenêtrage de l’étude constituent une adaptation de la recette Google. [Checkpoint Google](https://huggingface.co/google/medgemma-1.5-4b-it) · [Conversion Unsloth](https://huggingface.co/unsloth/medgemma-1.5-4b-it-GGUF/tree/3855f948626b7ae42bccd082757f15078c53e758)", "",
                  f"- Manifeste figé et réponses brutes dans `{root}` sur la station.",
                  f"- SHA-256 du manifeste `{sha256(root / 'manifest.json')}`.",
                  f"- SHA-256 du code d’exécution `{sha256(root / 'volumetric.py')}`. Environnement Python de la release `20261106-7b5f15d85c19`.",
                  "- 80 mosaïques historiques identiques à l’octet près. Pour chaque variante et tâche, les deux séries de 16 utilisent le même jeu de fichiers. Les panneaux du contrôle `axial3` ont été vérifiés pixel pour pixel.",
                  "- Commande exécutée sous le verrou `~/coordination/gpu0.lock`. `bash volumetric_run.sh \"$PWD\" medgemma15 qwen tencent` depuis le dossier de campagne. Le lanceur reprend à partir des fichiers de réponses déjà enregistrés."])
    if (root / "attempt-1/campaign.exit").exists():
        lines.extend(["- La première tentative est conservée dans `attempt-1/`. La reprise a corrigé le chemin Tencent et l’échauffement avant de vérifier le placement GPU. Elle sépare aussi le contrôle du nombre d’images encodées du résultat de la sonde de lecture de la dernière image."])
        old_qwen = root / "attempt-1/judgments/qwen"
        pilot = [r for r in rows if r["patient"] <= 2 and r["format"] in FORMATS]
        pairs = [(read_json(old_qwen / f"{r['id']}.json"), all_scores["qwen"].get(
                  (r["patient"], r["format"], r["task"], r["variant"]), {})) for r in pilot
                 if (old_qwen / f"{r['id']}.json").exists()]
        pairs = [(a, b) for a, b in pairs if a.get("status") == b.get("status") == "ok"]
        if pairs:
            matches = sum(a["score"] == b["score"] for a, b in pairs)
            lines.append(f"- Le pilote Qwen rejoué donne les mêmes notes sur **{matches}/{len(pairs)}** entrées comparables. Le premier passage reste hors des décomptes de la campagne.")
    for model, spec in specs.items():
        if spec:
            checkpoint = spec["model"]
            identity = checkpoint.get("digest", checkpoint.get("revision"))
            lines.append(f"- {MODELS[model]} exécuté via `{checkpoint['engine']}`, identifiant `{identity}`.")
    lines.extend(["", "La couverture du volume, la résolution effectivement encodée et le nombre de jetons diffèrent entre une mosaïque et plusieurs images. La comparaison des deux séries à 16 coupes contrôle le contenu des images. Une sensibilité à l’ordre peut aussi refléter une préférence de position dans la requête. Les huit patients restent l’effectif pertinent pour le classement.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(report(args.campaign), encoding="utf-8")
