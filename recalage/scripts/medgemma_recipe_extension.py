"""Extend the MedGemma CT recipe comparison to DIR-Lab cases 3–10."""

import argparse
import signal
import statistics
from pathlib import Path

import SimpleITK as sitk

from common import digest, read_json, sha256, write_json
from judges import validate
from medgemma_recipe import OLD, WINDOWS, render_rgb, run
from volumetric import BASE, NEUTRAL_PROMPTS, VARIANTS, source_image

PATIENTS = range(3, 11)
ALIGNMENT = ("reference", "bspline_early")
FORMATS = {"plausibility": ("gray16", "rgb16_tags"), "alignment": ("overlay16", "overlay16_tags")}
EXPECTED = 112


def prepare(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    original = read_json(OLD / "manifest.json")
    index = {(r["patient"], r["variant"], r["task"]): r for r in original["records"] if r["format"] == "axial16"}
    images = out / "rgb"
    images.mkdir(parents=True, exist_ok=True)
    records, fingerprints = [], {}
    for p in PATIENTS:
        folder = BASE / "runs/bank-v1" / f"case{p:02d}"
        fixed = sitk.ReadImage(str(folder / "fixed.nii.gz"))
        for variant in VARIANTS:
            registered, metrics, source_hash = source_image(p, variant, fixed, folder)
            assert fixed.IsSameImageGeometryAs(registered)
            for task, formats in FORMATS.items():
                if task == "alignment" and variant not in ALIGNMENT:
                    continue
                previous = index[p, variant, task]
                assert source_hash == previous["source_sha256"]
                z = previous["z"]
                assert len(z) == 16 and z == sorted(set(z))
                historical = [str(OLD / "images" / path) for path in previous["images"]]
                for path, name in zip(historical, previous["images"], strict=True):
                    assert sha256(path) == original["image_sha256"][name]
                rendered = {}
                if task == "plausibility":
                    rendered = render_rgb(sitk.GetArrayViewFromImage(registered), z, f"p{p}-{variant}", images)
                for layout in formats:
                    paths = [rendered[level] for level in z] if layout == "rgb16_tags" else historical
                    for path in set(paths) - fingerprints.keys():
                        fingerprints[path] = sha256(path)
                    records.append({"id": f"p{p}-{variant}-{layout}", "patient": p, "variant": variant,
                                    "task": task, "format": layout, "images": paths, "z": z,
                                    "historical_id": previous["id"], "tre": float(metrics["tre_mean_mm"])})
        print(f"Prepared case {p}", flush=True)
    assert len(records) == len({r["id"] for r in records}) == EXPECTED
    write_json(out / "manifest.json", dict(rows=records, sha256=fingerprints, windows=WINDOWS, prompts=NEUTRAL_PROMPTS))


def report(out):
    manifest = read_json(out / "manifest.json")
    frozen = read_json(out / "frozen.json")
    assert frozen["manifest"] == sha256(out / "manifest.json")
    wanted = {row["id"] for row in manifest["rows"]}
    paths = {p.stem: p for p in (out / "judgments").glob("*.json")}
    assert set(paths) <= wanted
    scores, records, data = {}, {}, {}
    repeated = []
    for row in manifest["rows"]:
        key = (row["patient"], row["format"], row["variant"])
        data[key] = row
        if row["id"] not in paths:
            continue
        r = read_json(paths[row["id"]])
        assert r["id"] == row["id"] and r["spec"] == digest(frozen)
        records[key] = r
        if r["status"] == "ok":
            assert validate(r["raw"])["score"] == r["score"]
            scores[key] = r["score"]
            if row["format"] in ("gray16", "overlay16"):
                old = read_json(OLD / "judgments/medgemma15" / (row["historical_id"] + ".json"))
                repeated.append(r["score"] == old.get("score"))
    for p in PATIENTS:
        for v in ALIGNMENT:
            assert data[p, "overlay16", v]["images"] == data[p, "overlay16_tags", v]["images"]
            assert data[p, "gray16", v]["z"] == data[p, "rgb16_tags", v]["z"]
        assert data[p, "overlay16", "reference"]["tre"] < data[p, "overlay16", "bspline_early"]["tre"]

    def diff(p, f, a, b):
        first, second = scores.get((p, f, a)), scores.get((p, f, b))
        return None if first is None or second is None else first - second

    def counts(values):
        valid = [v for v in values if v is not None]
        return (sum(v > 0 for v in valid), sum(v == 0 for v in valid), sum(v < 0 for v in valid), len(values) - len(valid))

    lines = ["# Extension DIR-Lab · Préparation CT de Google avec MedGemma 1.5", "",
             f"**{len(scores)}/{EXPECTED}** réponses valides, {len(records)-len(scores)} invalides et {EXPECTED-len(records)} absentes. Cas 3 à 10. Le pilote sur les cas 1–2 a servi à définir les comparaisons. Les huit cas de l’extension avaient déjà été évalués dans le benchmark volumique. Les résultats restent exploratoires.", "",
             "Même modèle MedGemma 1.5 4B Q8_0, mêmes variantes, mêmes hauteurs et même question par tâche. La comparaison de plausibilité change ensemble le fenêtrage RGB, la préparation à 896 × 896 et les repères `SLICE`. Pour l’alignement, les fichiers image sont identiques et seuls les repères sont ajoutés.", "",
             "[Pilote cas 1–2](../medgemma-recipe-20261112/RESTITUTION_RECETTE_MEDGEMMA.md) · [Protocole volumique](../../PROTOCOLE_VLM_VOLUMIQUE.md) · [Recette Google](https://arxiv.org/html/2604.05081v1#S2.SS3.SSS1)", "",
             "## Plausibilité", "",
             "Un pli est compté comme détecté quand sa note est strictement inférieure à celle du CT sans recalage. La référence et la translation servent à repérer les pénalités hors du contrôle sévère. Ces comparaisons ne valent pas une annotation clinique de plausibilité.", "",
             "| Format | Plis pénalisés | Références pénalisées vs CT initial | Translations pénalisées vs CT initial | Écart moyen initial − plis |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for f in FORMATS["plausibility"]:
        gaps = [[diff(p, f, "identity", v) for p in PATIENTS] for v in ("fold", "reference", "rigid_control")]
        valid = [v for v in gaps[0] if v is not None]
        delta = f"{statistics.mean(valid):.2f}" if valid else "—"
        summary = [f"{counts(g)[0]}/{len(PATIENTS)-counts(g)[3]}" for g in gaps]
        lines.append(f"| `{f}` | {' | '.join(summary)} | {delta} |")
    paired = [(diff(p, "gray16", "identity", "fold"), diff(p, "rgb16_tags", "identity", "fold")) for p in PATIENTS]
    delta = counts([None if None in (a, b) else b-a for a, b in paired])
    lines.extend(["", f"La pénalité des plis augmente sur **{delta[0]}**, reste identique sur **{delta[1]}** et diminue sur **{delta[2]}** des huit patients. {delta[3]} paire incomplète.", "",
                  "## Alignement des deux recalages conventionnels", "",
                  "La référence a la TRE la plus basse sur chacun des huit patients. Une note supérieure pour la référence compte comme un classement correct.", "",
                  "| Format | Corrects | Égalités | Inversions | Paires absentes |", "| --- | ---: | ---: | ---: | ---: |"])
    for f in FORMATS["alignment"]:
        c = counts([diff(p, f, "reference", "bspline_early") for p in PATIENTS])
        lines.append(f"| `{f}` | {' | '.join(map(str, c))} |")
    lines.extend(["", "## Scores par patient", "",
                  "Pour la plausibilité, chaque cellule donne `initial / B-spline précoce / référence / translation / plis`. Pour l’alignement, elle donne `référence / B-spline précoce`.", "",
                  "| Cas | TRE réf. / précoce (mm) | Plausibilité gris | Plausibilité RGB + repères | Alignement | Alignement + repères |",
                  "| ---: | --- | --- | --- | --- | --- |"])
    for p in PATIENTS:
        tre = " / ".join(f"{data[p, 'overlay16', v]['tre']:.2f}" for v in ALIGNMENT)
        columns = [" / ".join(str(scores.get((p, f, v), "—")) for v in variants) for task, variants in
                   [("plausibility", VARIANTS), ("alignment", ALIGNMENT)] for f in FORMATS[task]]
        lines.append(f"| {p} | {tre} | {' | '.join(columns)} |")
    probe = read_json(out / "interleaving.json")
    assert probe["rgb16_tags"]["image_count"] == 16
    lines.extend(["", "## Vérification et reprise", "",
                  f"Les rendus historiques rejoués reproduisent **{sum(repeated)}/{len(repeated)}** notes. Les 16 marqueurs image intercalés ont été contrôlés dans le rendu interne d’Ollama. La couverture prévue est de 80 requêtes de plausibilité et 32 d’alignement.", "",
                  f"Manifeste et réponses brutes sur la station dans `{out}`. Empreinte du modèle `{frozen['model']}`. Commande d’exécution sous le verrou GPU `python medgemma_recipe_extension.py \"$PWD\" run`. Les 85 coupes et les défauts plus subtils restent des pistes séparées.", ""])
    (out / "RESTITUTION_EXTENSION_MEDGEMMA.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("prepare", "run", "report"))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: exit(143))
    {"prepare": prepare, "run": run, "report": report}[args.stage](args.out)
