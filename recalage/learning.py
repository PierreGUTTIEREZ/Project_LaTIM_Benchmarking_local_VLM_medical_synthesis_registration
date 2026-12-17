"""Expérience aval : même petit U-Net 3D et même budget pour chaque sélection.

Les cibles sont des champs conventionnels, jamais des scores VLM. Les contrôles
artificiels sont exclus. L'option CPU sert aux tests ; CUDA exige une réservation.
"""

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from torch import nn
from torch.nn import functional as F

from common import bind_run, config, read_json, sha256, write_json
from geometry import field_image, inverse_error, jacobian, tre
from gpu import check_deadline, compute_processes, gpu_session


class SmallUNet(nn.Module):
    """Deux niveaux : une base pédagogique, pas un modèle SOTA."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(2, 8, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv3d(8, 8, 3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.bottom = nn.Sequential(nn.Conv3d(8, 16, 3, padding=1), nn.LeakyReLU(0.1))
        self.decoder = nn.Sequential(
            nn.Conv3d(24, 8, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv3d(8, 3, 3, padding=1)
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x):
        a = self.encoder(x)
        b = self.bottom(F.avg_pool3d(a, 2))
        b = F.interpolate(b, size=a.shape[2:], mode="trilinear", align_corners=True)
        return 10 * self.decoder(torch.cat([a, b], dim=1))  # Déplacements physiques xyz, mm.


def choose(bank, benchmark, out):
    cfg = config()["downstream"]
    sources = benchmark if isinstance(benchmark, list) else [benchmark]
    responses = [read_json(p) for source in sources for p in source.glob("responses/*.json")]
    scores, score_repeats = {}, {}
    for r in responses:
        item = r["input"]
        if (
            r["model"] == cfg["judge"]
            and r["status"] == "ok"
            and item["condition"] == "alignment"
            and item["split"] == "train"
        ):
            key = (item["patient"], item["variant"])
            scores.setdefault(key, []).append(r["judgment"]["score"])
            score_repeats.setdefault(key, []).append(r["repeat"])
    candidates = [read_json(p) for p in bank.glob("case*/*/result.json")]
    candidates = [r for r in candidates if r["split"] == "train" and r["eligible_training"]]
    # Même filtre numérique pour les trois bras : son effet n'est pas attribué au VLM.
    candidates = sorted(
        [r for r in candidates if r["metrics"]["fold_fraction"] <= 0.01],
        key=lambda r: (r["patient"], r["variant"]),
    )
    expected_patients = set(config()["splits"]["train"])
    if {r["patient"] for r in candidates} != expected_patients:
        raise ValueError("Banque d'entraînement incomplète")
    if any((r["patient"], r["variant"]) not in scores for r in candidates):
        raise ValueError("Jugements VLM manquants : ne pas fabriquer une sélection")
    if any(len(scores[r["patient"], r["variant"]]) != config()["repeats"] for r in candidates):
        raise ValueError(
            "Trois jugements valides requis par candidat ; vérifier les sources et doublons"
        )
    if any(
        set(score_repeats[r["patient"], r["variant"]]) != set(range(config()["repeats"]))
        for r in candidates
    ):
        raise ValueError("Répétitions manquantes ou dupliquées")
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        tie_rng = np.random.default_rng(seed + 10000)
        selections = {name: [] for name in ["vlm", "random", "oracle"]}
        for patient in sorted(expected_patients):
            rows = [r for r in candidates if r["patient"] == patient]
            k = cfg["per_patient"]
            if len(rows) < k:
                raise ValueError("Budget impossible après le filtre numérique")
            ties = tie_rng.random(len(rows))
            orders = {
                "random": rng.permutation(len(rows)),
                "oracle": sorted(range(len(rows)), key=lambda i: rows[i]["metrics"]["tre_mean_mm"]),
                "vlm": sorted(
                    range(len(rows)),
                    key=lambda i: (-np.mean(scores[patient, rows[i]["variant"]]), ties[i]),
                ),
            }
            for method, order in orders.items():
                selections[method] += [
                    {
                        "patient": patient,
                        "variant": rows[int(i)]["variant"],
                        "field_sha256": rows[int(i)]["artifacts"]["forward.nii.gz"],
                    }
                    for i in order[:k]
                ]
        for method, selection in selections.items():
            write_json(
                out / f"{method}_{seed}.json",
                {
                    "method": method,
                    "seed": seed,
                    "examples": selection,
                    "config": cfg,
                    "judge": cfg["judge"],
                    "candidate_pool": [(r["patient"], r["variant"]) for r in candidates],
                    "benchmark_runs": [read_json(source / "run.json") for source in sources],
                    "tie_break": "VLM score ties: seeded random permutation, seed + 10000; no TRE used",
                    "numerical_filter": "fold_fraction <= 0.01, shared by all arms",
                },
            )


def resized(image, shape):
    size = list(shape[::-1])
    spacing = ((np.array(image.GetSize()) - 1) * image.GetSpacing() / (np.array(size) - 1)).tolist()
    return sitk.Resample(
        image,
        size,
        sitk.Transform(),
        sitk.sitkLinear,
        image.GetOrigin(),
        spacing,
        image.GetDirection(),
        -1024,
        image.GetPixelID(),
    )


def load_pair(bank, patient, shape):
    folder = bank / f"case{patient:02}"
    reference = sitk.ReadImage(str(folder / "fixed.nii.gz"))
    f = resized(reference, shape)
    m = sitk.Resample(sitk.ReadImage(str(folder / "moving.nii.gz")), f)
    images = np.stack([sitk.GetArrayFromImage(im) for im in [f, m]])
    images = np.clip((images + 1000) / 1200, 0, 1).astype(np.float32)
    return torch.from_numpy(images)[None], f, reference


def evaluate(model, bank, data, patients, shape, device):
    rows = []
    model.eval()
    with torch.inference_mode():
        for patient in patients:
            pair, low, reference = load_pair(bank, patient, shape)
            prediction = model(pair.to(device)).cpu().numpy()[0].transpose(1, 2, 3, 0)
            reverse = model(pair.flip(1).to(device)).cpu().numpy()[0].transpose(1, 2, 3, 0)
            u = sitk.GetArrayFromImage(sitk.Resample(field_image(prediction, low), reference))
            v = sitk.GetArrayFromImage(sitk.Resample(field_image(reverse, low), reference))
            folder = data / f"case{patient:02}"
            pf, pm = [np.load(folder / f"{role}_points.npy") for role in ["fixed", "moving"]]
            errors = tre(u, reference, pf, pm)
            j = jacobian(u, reference)
            ice, coverage = inverse_error(u, v, reference, reference)
            rows.append(
                {
                    "patient": patient,
                    "tre_mean_mm": float(errors.mean()),
                    "fold_fraction": float((j <= 0).mean()),
                    "inverse_mean_mm": float(ice.mean()),
                    "inverse_domain_fraction": coverage,
                }
            )
    return rows


def train(args):
    cfg = config()
    settings = cfg["downstream"]
    selection = read_json(args.selection)
    seed = selection["seed"]
    if {r["patient"] for r in selection["examples"]} != set(cfg["splits"]["train"]):
        raise ValueError("Les exemples doivent venir uniquement de tous les patients train")
    run_id = bind_run(
        args.out,
        {
            "stage": "learning",
            "selection": selection,
            "bank": read_json(args.bank / "run.json"),
            "config": cfg,
        },
    )
    completed = args.out / "test.json"
    if completed.exists():
        old = read_json(completed)
        if old.get("run_id") == run_id and old.get("completed_steps") == settings["steps"]:
            print("Entraînement déjà terminé :", args.out, flush=True)
            return
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(seed)
    # CUDA avertit pour les opérations dont PyTorch ne fournit pas de version déterministe.
    torch.use_deterministic_algorithms(True, warn_only=args.device == "cuda")
    rng = np.random.default_rng(seed)
    device = args.device
    context = (
        gpu_session(args.reservation, scope="learning") if device == "cuda" else nullcontext(None)
    )
    with context as deadline:
        started = time.monotonic()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = SmallUNet().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        examples = []
        for item in selection["examples"]:
            pair, low, _ = load_pair(args.bank, item["patient"], settings["shape_zyx"])
            path = args.bank / f"case{item['patient']:02}" / item["variant"] / "forward.nii.gz"
            if sha256(path) != item["field_sha256"]:
                raise ValueError("Champ cible modifié")
            field = sitk.Resample(sitk.ReadImage(str(path)), low)
            label = torch.from_numpy(sitk.GetArrayFromImage(field).transpose(3, 0, 1, 2).copy())[
                None
            ]
            examples.append((pair.to(device), label.to(device)))
        checkpoint = args.out / "last.pt"
        first, best, best_step = 0, float("inf"), 0
        best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history = []
        if checkpoint.exists():
            saved = torch.load(
                checkpoint, map_location=device, weights_only=False
            )  # Notre propre fichier.
            if saved["run_id"] != run_id:
                raise ValueError("Checkpoint incompatible")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            first, best, history = saved["step"], saved["best"], saved["history"]
            best_step = saved.get("best_step", 0)
            best_model = saved["best_model"]
            rng.bit_generator.state = saved["rng"]
        for step in range(first, settings["steps"]):
            if deadline is not None:
                check_deadline(deadline)
                if step % 10 == 0 and compute_processes(allow_ours=True):
                    raise RuntimeError(
                        "Autre calcul GPU détecté : arrêt avec le dernier checkpoint"
                    )
            model.train()
            pair, label = examples[int(rng.integers(len(examples)))]
            prediction = model(pair)
            supervised = F.mse_loss(prediction / 10, label / 10)
            smoothness = sum((prediction.diff(dim=axis) / 10).square().mean() for axis in [2, 3, 4])
            loss = supervised + settings["smooth_weight"] * smoothness
            if not torch.isfinite(loss):
                raise RuntimeError("Loss non finie : ne pas poursuivre l'entraînement")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % 25 == 0 or step + 1 == settings["steps"]:
                validation = evaluate(
                    model,
                    args.bank,
                    args.data,
                    cfg["splits"]["validation"],
                    settings["shape_zyx"],
                    device,
                )
                criterion = float(np.mean([r["tre_mean_mm"] for r in validation]))
                history.append(
                    {
                        "step": step + 1,
                        "loss": float(loss.detach().cpu()),
                        "validation_tre_mm": criterion,
                    }
                )
                improved = criterion < best
                best = min(best, criterion)
                if improved:
                    best_step = step + 1
                    best_model = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                state = {
                    "run_id": run_id,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "best": best,
                    "best_step": best_step,
                    "rng": rng.bit_generator.state,
                    "history": history,
                    "best_model": best_model,
                }
                temporary = args.out / "temporary.pt"
                torch.save(state, temporary)
                temporary.replace(checkpoint)
                write_json(args.out / "history.json", history)
                print(history[-1], flush=True)
        model.load_state_dict(best_model)
        results = evaluate(
            model, args.bank, args.data, cfg["splits"]["test"], settings["shape_zyx"], device
        )
        write_json(
            args.out / "test.json",
            {
                "selection": selection["method"],
                "seed": seed,
                "patients": results,
                "parameters": sum(p.numel() for p in model.parameters()),
                "best_validation_tre_mm": best,
                "best_step": best_step,
                "completed_steps": settings["steps"],
                "run_id": run_id,
                "session_seconds": time.monotonic() - started,
                "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda"
                else None,
                "torch_version": torch.__version__,
            },
        )


def compare(runs, out):
    """Différences appariées ; moyenner les graines avant le bootstrap patients."""
    from analyze import clustered_interval, csv_file

    records = [read_json(p) for p in runs.glob("*/test.json")]
    expected = {
        (m, s) for m in ["vlm", "random", "oracle"] for s in config()["downstream"]["seeds"]
    }
    if {(r["selection"], r["seed"]) for r in records} != expected:
        raise ValueError("Terminer les trois sélections et toutes les graines avant de comparer")
    rows = [
        {"method": r["selection"], "seed": r["seed"], **patient}
        for r in records
        for patient in r["patients"]
    ]
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "learning.csv", rows)
    means = {
        (method, patient): float(
            np.mean(
                [
                    r["tre_mean_mm"]
                    for r in rows
                    if r["method"] == method and r["patient"] == patient
                ]
            )
        )
        for method in ["vlm", "random", "oracle"]
        for patient in config()["splits"]["test"]
    }
    result = {}
    for other in ["random", "oracle"]:
        paired = [
            {"patient": p, "difference": means["vlm", p] - means[other, p]}
            for p in config()["splits"]["test"]
        ]
        result[f"vlm_minus_{other}_tre_mm"] = clustered_interval(
            paired,
            lambda rr: float(np.mean([r["difference"] for r in rr])),
            config()["bootstrap_patients"],
        )
    write_json(out / "learning_comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("select")
    for name in ["bank", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--benchmark", type=Path, nargs="+", required=True)
    p = sub.add_parser("train")
    for name in ["bank", "data", "selection", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--reservation", type=Path)
    p = sub.add_parser("compare")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "select":
        choose(args.bank, args.benchmark, args.out)
    elif args.stage == "compare":
        compare(args.runs, args.out)
    else:
        if args.device == "cuda" and args.reservation is None:
            parser.error("--reservation est obligatoire avec --device cuda")
        train(args)
