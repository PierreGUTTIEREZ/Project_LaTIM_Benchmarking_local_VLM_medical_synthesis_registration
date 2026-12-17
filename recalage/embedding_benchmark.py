"""Benchmark apparié des projecteurs visuels sur les entrées pTVreg figées."""

import argparse
import contextlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import digest, read_json, sha256, write_json
from scripts.embedding_encoder import VISUAL_SHAPES, VisualEncoder
from scripts.embedding_panels import PanelSource, plan_series
from scripts.embedding_scores import ImageCache, score_series

PROJECT = Path(os.getenv("LATIM_PROJECT_DIR", Path.home() / "projets/groupe32")).expanduser()
VLM = PROJECT / "runs/benchmark-ptvreg-20261126"
RULES = dict(minimum_patch_coverage=0.5, cosine_tie=1e-5, ncc_tie=1e-5, tre_tie_mm=0.05,
             score="patch_mean", fold_region="planned_ellipsoid", ncc="within_patch_masked_HU",
             example="first_maximum_fold_hit_then_roi_area", fold_detection_threshold=None)
CASES = {"pilot": [1, 2], "exploratory": list(range(3, 11))}
MODEL_DIR = PROJECT / "cache/embeddings-visuels-20261204"


def load_plan(args):
    base = args.manifest
    if base is None:
        common = read_json(VLM / "format_fixe.json")["common"]
        base = VLM / f"{common}-orientation-v2/manifest-placement-strong.json"
    base = base.resolve(strict=True)
    paths = [base]
    companion = args.companion
    if companion is None and base.parent.name == "mosaic3-orientation-v2":
        companion = base.parent.parent / "series16-orientation-v2" / base.name
    if companion and companion.resolve(strict=True) != base:
        paths.append(companion.resolve(strict=True))
    sources, specs, hashes = {}, [], []
    seen = set()
    for i, path in enumerate(paths):
        manifest_hash = sha256(path)
        hashes.append(manifest_hash)
        manifest = read_json(path)
        source = PanelSource(path, args.bank, args.masks, strong_bank=args.strong_bank)
        sources[manifest_hash] = source
        experiments = ("alignment", "folds") if i == 0 else ("folds",)
        for spec in plan_series(manifest, CASES[args.partition], experiments=experiments):
            if i and (len(spec["indices"]) != 16 or spec["series_id"] in seen):
                continue
            if spec["series_id"] in seen:
                raise ValueError(f"Série en double : {spec['series_id']}")
            seen.add(spec["series_id"])
            specs.append({**spec, "source_manifest_sha256": manifest_hash})
    for case in CASES[args.partition]:
        for task in ("alignment", "folds"):
            if not any(s["case"] == case and s["experiment"] == task for s in specs):
                raise ValueError(f"Plan incomplet pour le cas {case}, tâche {task}")
    # Keep a native candidate loaded across plans and formats. Reuse fixed/witness grids.
    specs.sort(key=lambda s: (s["case"], s["experiment"], s["source_manifest_sha256"],
                              str(s["variant"]), str(s["site"]), s["orientation"], s["format"]))
    return specs, sources, hashes


def summarize_plan(specs):
    return dict(series=len(specs), slices=sum(len(s["indices"]) for s in specs),
                cases=sorted({s["case"] for s in specs}), groups=dict(sorted(Counter(
                    f"{s['experiment']}/{s['format']}/{s['orientation']}" for s in specs).items())))


def source_hashes(sources, specs):
    hashes = {}
    for key, source in sources.items():
        selected = [s for s in specs if s["source_manifest_sha256"] == key]
        if selected:
            hashes[key] = source.fingerprint(selected)
    return hashes


def check_inputs(specs, sources):
    """Vérifie tout le matériel puis lit un exemple de chaque présentation, sur CPU."""
    examples = []
    seen = set()
    # Also exercise the reconstruction of J < 0 on measured folds.
    for spec in sorted(specs, key=lambda s: (s["case"], -(s["target_mm3"] or 0))):
        key = (spec["case"], spec["experiment"], spec["orientation"], spec["format"])
        if key in seen:
            continue
        seen.add(key)
        n = nonempty = hits = 0
        for s in sources[spec["source_manifest_sha256"]].slices(spec, verify_render=True):
            if s["reference"].size != s["candidate"].size or s["roi"].shape != s["reference_hu"].shape:
                raise ValueError(f"Panneaux incompatibles : {key}")
            n += 1
            nonempty += int(s["roi"].any())
            hits += int(s["fold_hit"])
        if n != len(spec["indices"]):
            raise ValueError(f"Coupes manquantes : {key}")
        examples.append(dict(case=key[0], experiment=key[1], orientation=key[2], format=key[3],
                             n_slices=n, n_roi_slices=nonempty, n_fold_hits=hits))
    return examples


def code_stamp():
    import common
    import final_inputs
    import final_manifest
    import final_placement
    import final_severity
    from explorateur_plis import station
    from scripts import embedding_encoder, embedding_panels, embedding_scores

    modules = [common, final_inputs, final_manifest, final_placement, final_severity,
               station, embedding_encoder, embedding_panels, embedding_scores]
    paths = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return {f.name: sha256(f) for f in paths}


def row_path(folder, spec):
    return folder / "rows" / (digest(spec["series_id"]) + ".json")


def committed_row(folder, spec, run_hash):
    path = row_path(folder, spec)
    if not path.exists():
        return None
    row = read_json(path)
    checksum = row.pop("row_sha256")
    if (digest(row) != checksum or row["run_sha256"] != run_hash
            or row["series_id"] != spec["series_id"]):
        raise ValueError(f"Résultat incompatible ou corrompu : {path}")
    if row["map_file"] and sha256(folder / row["map_file"]) != row["map_sha256"]:
        raise ValueError(f"Carte modifiée : {path}")
    return row


def write_map(folder, stem, example):
    if example is None:
        return None, None
    rel = Path("maps") / (stem + ".npz")
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **example)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    return rel.as_posix(), sha256(path)


def bind(path, value):
    # La sérialisation canonise Path/tuple et les éventuelles clés numériques.
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Protocole ou entrées modifiés ; utiliser un autre dossier : {path}")
    else:
        write_json(path, value)
    return digest(value)


@contextlib.contextmanager
def output_lock(root):
    import fcntl
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def frozen_pilot(root):
    folder = root / "pilot"
    run = read_json(folder / "run.json")
    if run["partition"] != "pilot" or not run["series_ids"]:
        raise ValueError("Classeur de pilote incompatible")
    signature = digest(run)
    statuses = Counter()
    for series_id in run["series_ids"]:
        row = committed_row(folder, dict(series_id=series_id), signature)
        if row is None:
            raise ValueError("Pilote incomplet : reprendre le pilote avant le gel")
        if row["status"] == "ok":
            statuses[row["case"], row["experiment"]] += 1
    if not all(statuses[patient, task] for patient in CASES["pilot"] for task in ["alignment", "folds"]):
        raise ValueError("Pas de mesure exploitable sur un des patients/tâches du pilote")
    return dict(pilot_sha256=signature, protocol=run["protocol"])


def check_identity(encoder):
    size = tuple(encoder.provenance["input_size"])
    image = Image.new("RGB", size, (52, 52, 52))
    ImageDraw.Draw(image).rectangle((130, 90, 220, 300), fill=(208, 208, 208))
    before = encoder.native_calls
    original, shifted = encoder.encode([image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)])
    calls = encoder.native_calls - before
    repeated = encoder.encode([image])[0]
    expected = tuple(encoder.provenance["shape"])
    if any(a.shape != expected or not np.isfinite(a).all() for a in (original, shifted, repeated)):
        raise ValueError("Grille de qualification invalide")

    def distance(other):
        denom = np.linalg.norm(original, axis=2) * np.linalg.norm(other, axis=2)
        if np.any(denom <= 0):
            raise ValueError("Vecteur nul dans la grille de qualification")
        return 1 - np.einsum("ijk,ijk->ij", original, other) / denom

    err = float(np.max(np.abs(distance(repeated))))
    signal = float(distance(shifted).mean(dtype=np.float64))
    if err > 1e-5 or signal <= 1e-5:
        raise ValueError(f"Échec du contrôle synthétique : identité {err:.3g}, miroir {signal:.3g}")
    return dict(shape=list(expected), max_identity_distance=err, mean_mirror_distance=signal,
                native_calls_for_two_images=calls)


def run(args, specs, sources, manifests, start):
    from final_engine import sample_vram
    from gpu import check_deadline, gpu_session

    root, folder = args.output, args.output / args.partition
    rules = {**RULES, "minimum_patch_coverage": args.minimum_coverage,
             "cosine_tie": args.cosine_tie, "ncc_tie": args.ncc_tie}
    if not 0 < args.minimum_coverage <= 1 or not all(np.isfinite(t) and t >= 0 for t in (args.cosine_tie, args.ncc_tie)):
        raise ValueError("Seuils d'inclusion ou d'égalité invalides")
    if args.batch < 1 or args.cache_mib < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("Valeur de lot ou cache invalide")
    with output_lock(root):
        frozen = None
        if args.partition == "exploratory":
            frozen = frozen_pilot(root)
            if read_json(root / "freeze.json") != frozen:
                raise ValueError("Gel du pilote absent ou invalide")
        # Source vérifiée avant acquisition et chargement du GPU.
        inputs = source_hashes(sources, specs)
        reservation = read_json(args.reservation)
        scope = reservation.get("scope") or ("pilot" if args.partition == "pilot" else "final")
        if scope not in {"pilot", "final"} or (args.partition == "exploratory" and scope != "final"):
            raise ValueError("La réservation doit couvrir la phase pilote ou finale demandée")
        if Path(reservation["lock"]).resolve() != (Path.home() / "coordination/gpu0.lock").resolve():
            raise ValueError("Le lanceur station utilise le verrou commun ~/coordination/gpu0.lock")
        with (gpu_session(args.reservation, scope=scope) as deadline, sample_vram() as samples,
              contextlib.ExitStack() as stack):
            check_deadline(deadline)
            encoder = stack.enter_context(VisualEncoder(args.model_dir, device="cuda", model=args.encoder))
            protocol = dict(rules=rules, encoder=encoder.provenance, manifests=manifests,
                            source_code=code_stamp(), batch=args.batch, cache_mib=args.cache_mib,
                            python=platform.python_version(), dependencies={p: importlib.metadata.version(p)
                                for p in ("numpy", "scipy", "nibabel", "pillow", "simpleitk")})
            if frozen and protocol != frozen["protocol"]:
                raise ValueError("Paramètres exploratoires différents du gel pilote")
            run_hash = bind(folder / "run.json", dict(protocol=protocol, partition=args.partition,
                            manifest_sha256=manifests[0], companion_sha256=next(iter(manifests[1:]), None),
                            input_sha256=inputs, series_ids=[s["series_id"] for s in specs]))
            warm = check_identity(encoder)
            calls_before = encoder.native_calls
            cache = ImageCache(encoder, args.cache_mib * 1024**2)
            attempt = uuid.uuid4().hex
            attempt_path = folder / "attempts" / (attempt + ".json")
            profile = dict(attempt=attempt, status="running", run_sha256=run_hash, identity=warm,
                           written=0, reused=0, pid=os.getpid(), run_arguments=sys.argv[1:],
                           memory_unit="MiB whole device, nvidia-smi sampled every 0.5 s")
            write_json(attempt_path, profile)
            try:
                for spec in specs:
                    check_deadline(deadline)
                    if committed_row(folder, spec, run_hash):
                        profile["reused"] += 1
                        continue
                    if profile["written"] == args.limit:
                        profile["status"] = "partial"
                        break
                    tick = time.monotonic()
                    src = sources[spec["source_manifest_sha256"]]
                    row, example = score_series(src.slices(spec), spec, cache, args.batch,
                                                args.minimum_coverage, lambda: check_deadline(deadline))
                    path = row_path(folder, spec)
                    row["map_file"], row["map_sha256"] = write_map(folder, path.stem, example)
                    row.update(wall_seconds=time.monotonic() - tick, run_sha256=run_hash, attempt=attempt)
                    row["row_sha256"] = digest(row)
                    write_json(path, row)
                    profile["written"] += 1
                    if profile["written"] % 20 == 0:
                        print(f"{profile['written']} séries écrites, {profile['reused']} reprises", flush=True)
                else:
                    profile["status"] = "complete"
            finally:
                if profile["status"] == "running":
                    profile["status"] = "interrupted"
                profile.update(wall_seconds=time.monotonic() - start,
                               vram_peak_mib_sampled=max(samples, default=None), vram_samples=len(samples),
                               native_calls=encoder.native_calls - calls_before)
                write_json(attempt_path, profile)
                write_json(folder / "profile.json", profile)


def main(argv=None):
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    for action in ("plan", "check-inputs", "run"):
        sub = subs.add_parser(action)
        sub.add_argument("--partition", choices=CASES, default="pilot")
        sub.add_argument("--manifest", type=Path)
        sub.add_argument("--companion", type=Path)
        sub.add_argument("--bank", type=Path, default=VLM / "bank-v3")
        sub.add_argument("--strong-bank", type=Path, default=VLM / "bank-strong")
        sub.add_argument("--masks", type=Path, default=Path(os.getenv("LATIM_REGISTRATION_DIR", Path.home() / "registration")).expanduser() / "archives_anciens_scripts/masques")
        if action == "run":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--reservation", type=Path, required=True)
            sub.add_argument("--model-dir", type=Path, default=MODEL_DIR)
            sub.add_argument("--encoder", choices=VISUAL_SHAPES, default="qwen")
            sub.add_argument("--batch", type=int, default=4)
            sub.add_argument("--cache-mib", type=int, default=768)
            sub.add_argument("--limit", type=int, help="nouvelles séries maximum avant de rendre la carte")
            sub.add_argument("--minimum-coverage", type=float, default=RULES["minimum_patch_coverage"])
            sub.add_argument("--cosine-tie", type=float, default=RULES["cosine_tie"])
            sub.add_argument("--ncc-tie", type=float, default=RULES["ncc_tie"])
    subs.add_parser("freeze").add_argument("--output", type=Path, required=True)
    qualify = subs.add_parser("qualify-cpu", help="extraction et contrôle synthétique sur CPU")
    qualify.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    qualify.add_argument("--encoder", choices=VISUAL_SHAPES, default="qwen")
    qualify.add_argument("--threads", type=int, default=4)
    args = cli.parse_args(argv)
    if args.action == "freeze":
        with output_lock(args.output):
            bind(args.output / "freeze.json", frozen_pilot(args.output))
        return
    start = time.monotonic()
    if args.action == "qualify-cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        with VisualEncoder(args.model_dir, device="cpu", threads=args.threads, model=args.encoder) as encoder:
            check = check_identity(encoder)
            print(json.dumps(dict(**check, encoder=encoder.provenance,
                                  wall_seconds=time.monotonic() - start), indent=2))
        return
    specs, sources, manifests = load_plan(args)
    summary = summarize_plan(specs)
    if args.action == "check-inputs":
        summary.update(input_sha256=source_hashes(sources, specs), examples=check_inputs(specs, sources))
    print(json.dumps(summary, indent=2), flush=True)
    if args.action == "run":
        run(args, specs, sources, manifests, start)


if __name__ == "__main__":
    main()
