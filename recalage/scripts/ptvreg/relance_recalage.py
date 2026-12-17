#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recaler DIR-Lab T50 vers T00 avec pTVreg, puis calculer la TRE et les plis.

La phase d'évaluation lit les NIfTI et les repères source. Le CSV de suivi
est écrit dans le dossier de variantes ou à l'emplacement --metrics-csv.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

# ----------------------------------------------------------------------------
# Réglages
# ----------------------------------------------------------------------------

# Jeux de paramètres prédéfinis. "baseline" = configuration de référence.
PRESETS = {
    "baseline":        dict(spacing=4, lambda_reg=[0.11], iterations=[160, 120, 80]),
    "plus_iterations": dict(spacing=4, lambda_reg=[0.11], iterations=[300, 200, 150]),
    "lambda_bas":      dict(spacing=4, lambda_reg=[0.05], iterations=[160, 120, 80]),
    "lambda_bas_iter": dict(spacing=4, lambda_reg=[0.05], iterations=[300, 200, 150]),
}
METRIC = "lcc"
METRIC_PARAM = 2.1      # sigma du LCC en mm
BORDER = 5              # voxels ignorés au bord pour le Jacobien

COLUMNS = [
    "case", "variant", "spacing", "lambda_reg", "iterations", "clip",
    "tre_initial_mean_mm", "tre_final_mean_mm", "tre_final_median_mm",
    "tre_final_p95_mm", "tre_final_max_mm",
    "jac_min", "jac_median", "jac_pct_nonpositive",
    "time_s", "status", "updated_at",
]


# ----------------------------------------------------------------------------
# Mesures (TRE et Jacobien)
# ----------------------------------------------------------------------------

def calcul_tre(fixed_affine, moving_affine, flow, p_fixed, p_moving):
    """TRE avant et après recalage, en mm, pour chaque landmark.

    flow : champ de déplacement en VOXELS, défini sur la grille de l'image
           fixe, forme (X, Y, Z, 3). (Convention des sorties de pTVreg.)
    p_fixed, p_moving : landmarks en indices voxel 0-based, forme (N, 3).
    """
    x_fixed = nib.affines.apply_affine(fixed_affine, p_fixed)
    x_moving = nib.affines.apply_affine(moving_affine, p_moving)
    tre_avant = np.linalg.norm(x_fixed - x_moving, axis=1)

    deplacement = np.column_stack([
        map_coordinates(flow[..., c], p_fixed.T, order=1, mode="nearest")
        for c in range(3)
    ])
    predit_mm = nib.affines.apply_affine(moving_affine, p_fixed + deplacement)
    tre_apres = np.linalg.norm(predit_mm - x_moving, axis=1)
    return tre_avant, tre_apres


def calcul_jacobien(flow):
    """Déterminant du Jacobien de F(x) = x + u(x) (u en voxels).
    J <= 0 veut dire que la déformation se replie sur elle-même (folding)."""
    u = flow.astype(np.float32)
    ux_x, ux_y, ux_z = np.gradient(u[..., 0])
    uy_x, uy_y, uy_z = np.gradient(u[..., 1])
    uz_x, uz_y, uz_z = np.gradient(u[..., 2])
    a, b, c = 1 + ux_x, ux_y, ux_z
    d, e, f = uy_x, 1 + uy_y, uy_z
    g, h, i = uz_x, uz_y, 1 + uz_z
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def stats_jacobien(jac, border=BORDER):
    if border < 0 or any(n <= 2 * border for n in jac.shape):
        raise ValueError(f"Bord de {border} voxels incompatible avec le volume {jac.shape}")
    valide = jac[border:-border, border:-border, border:-border] if border else jac
    return (float(valide.min()),
            float(np.median(valide)),
            float(100 * np.mean(valide <= 0)))


# ----------------------------------------------------------------------------
# Chemins et fichiers
# ----------------------------------------------------------------------------

class Chemins:
    def __init__(self, base_dir, variante, results_root=None, variants_dir=None, metrics_csv=None):
        self.base = Path(base_dir)
        self.data = self.base / "data"
        self.existant = self.base / "results_new"
        variants_dir = variants_dir or self.base / "results_variantes"
        self.sortie = results_root or variants_dir / variante
        self.csv = metrics_csv or variants_dir / "metrics_variantes.csv"

    def volume(self, cas, phase):
        return self.data / f"Case{cas}" / f"{phase}.nii.gz"

    def landmarks(self, cas, phase):
        return self.data / "landmarks" / f"Case{cas}" / f"{phase}.txt"


def trouver_ptvreg(chemin_donne, base_dir):
    if chemin_donne:
        return chemin_donne
    trouve = shutil.which("ptvreg")
    if trouve:
        return trouve
    venv = Path(base_dir) / "pTVreg" / ".venv" / "bin" / "ptvreg"
    if venv.exists():
        return str(venv)
    sys.exit("ptvreg introuvable. Active le venv (source pTVreg/.venv/bin/activate) "
             "ou donne --ptvreg /chemin/vers/ptvreg")


def fmt(valeur):
    if valeur is None:
        return ""
    return f"{float(valeur):.4f}".replace(".", ",")


def maj_csv(chemin_csv, cas, variante, **valeurs):
    chemin_csv.parent.mkdir(parents=True, exist_ok=True)
    lignes = []
    if chemin_csv.exists():
        with open(chemin_csv, "r", encoding="utf-8-sig", newline="") as f:
            lecteur = csv.DictReader(f, delimiter=";")
            if lecteur.fieldnames != COLUMNS:
                raise ValueError(f"Colonnes inattendues dans {chemin_csv}")
            lignes = list(lecteur)

    ligne = next(
        (row for row in lignes if row["case"] == str(cas) and row["variant"] == variante), None
    )
    if ligne is None:
        ligne = {c: "" for c in COLUMNS}
        ligne["case"], ligne["variant"] = str(cas), variante
        lignes.append(ligne)
    # Une réévaluation en échec ne doit pas conserver les anciennes métriques.
    ligne.update({name: "" for name in COLUMNS[2:] if name != "time_s"})
    ligne.update(valeurs)
    ligne["updated_at"] = datetime.now().isoformat(timespec="seconds")

    tmp = chemin_csv.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        ecr = csv.DictWriter(f, fieldnames=COLUMNS, delimiter=";")
        ecr.writeheader()
        ecr.writerows(lignes)
    tmp.replace(chemin_csv)


# ----------------------------------------------------------------------------
# Diagnostic : comparer les 10 cas
# ----------------------------------------------------------------------------

def diagnostic(ch):
    print("DIAGNOSTIC DES 10 CAS (T00 = image fixe, T50 = image mobile)\n")
    for cas in range(1, 11):
        f00, f50 = ch.volume(cas, "T00"), ch.volume(cas, "T50")
        if not f00.exists() or not f50.exists():
            print(f"Case {cas}: fichiers manquants ({f00})\n")
            continue
        fixe, mobile = nib.load(str(f00)), nib.load(str(f50))
        print(f"Case {cas}: taille {fixe.shape}, "
              f"spacing {tuple(round(float(z), 2) for z in fixe.header.get_zooms()[:3])}, "
              f"orientation {''.join(nib.aff2axcodes(fixe.affine))}")
        print(f"   même taille T00/T50 : {fixe.shape == mobile.shape} | "
              f"même affine : {np.allclose(fixe.affine, mobile.affine, atol=1e-4)}")
        for nom, img in (("T00", fixe), ("T50", mobile)):
            v = np.asarray(img.dataobj, dtype=np.float32)
            p1, p50, p99 = np.percentile(v, [1, 50, 99])
            print(f"   intensités {nom} : min {v.min():8.1f} | p1 {p1:8.1f} | "
                  f"médiane {p50:8.1f} | p99 {p99:8.1f} | max {v.max():8.1f}")
            del v
        reg = ch.existant / f"Case{cas}" / "T50_registered.nii.gz"
        if reg.exists():
            r = nib.load(str(reg))
            print(f"   recalage existant : même affine que T00 : "
                  f"{np.allclose(fixe.affine, r.affine, atol=1e-4)} | "
                  f"même taille : {r.shape == fixe.shape}")
        print()
    print("À regarder : les intensités des cas 6 à 10 sont-elles dans la même "
          "plage que celles des cas 1 à 5 ?")


# ----------------------------------------------------------------------------
# Recalage + évaluation d'un cas
# ----------------------------------------------------------------------------

def lancer_recalage(ptvreg, ch, cas, params, rerun, cpu, deadline):
    dossier = ch.sortie / f"Case{cas}"
    dossier.mkdir(parents=True, exist_ok=True)
    registered = dossier / "T50_registered.nii.gz"
    flow = dossier / "flow.nii.gz"

    if registered.exists() and flow.exists() and not rerun:
        print(f"Case {cas}: déjà calculé, je passe (--rerun pour refaire).")
        return 0.0, True

    cmd = [ptvreg,
           "--fixed", str(ch.volume(cas, "T00")),
           "--moving", str(ch.volume(cas, "T50")),
           "--metric", METRIC,
           "--metric_param", str(METRIC_PARAM),
           "--spacing", str(params["spacing"]),
           "--lambda_reg", *map(str, params["lambda_reg"]),
           "--iterations", *map(str, params["iterations"])]
    if not cpu:
        cmd.append("--gpu")
    if params["clip"]:
        cmd += ["--clip", str(params["clip"][0]), str(params["clip"][1])]

    if params.get("masques"):
        masque = ch.base / "results_variantes" / "masques" / f"Case{cas}_T00_mask.nii.gz"
        if not masque.exists():
            print(f"Case {cas}: masque introuvable ({masque}). Lance d'abord creer_masques.py")
            return 0.0, False
        cmd += ["--fixed_mask", str(masque)]

    timeout = None
    if deadline is not None:
        timeout = (deadline - datetime.now(timezone.utc)).total_seconds() - 300
        if timeout <= 0:
            raise RuntimeError("Moins de cinq minutes de créneau disponibles")

    log = dossier / "registration.log"
    print(f"Case {cas}: recalage en cours (journal {log})", flush=True)
    debut = time.monotonic()
    # pTVreg écrit deux NIfTI. Un calcul en échec ne remplace aucun volume existant.
    with TemporaryDirectory(prefix=".ptvreg-", dir=dossier) as temp:
        temp = Path(temp)
        transient = [temp / registered.name, temp / flow.name]
        outputs = ["--output", str(transient[0]), "--warp", str(transient[1])]
        (dossier / "command.json").write_text(
            json.dumps([*cmd, "--output", str(registered), "--warp", str(flow)], indent=2),
            encoding="utf-8",
        )
        with log.open("w", encoding="utf-8") as stream:
            try:
                resultat = subprocess.run([*cmd, *outputs], stdout=stream, stderr=subprocess.STDOUT,
                                          timeout=timeout, check=False)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Créneau terminé pendant le cas {cas}. Voir {log}.") from exc
        duree = time.monotonic() - debut
        if resultat.returncode or not all(path.is_file() for path in transient):
            print(f"Case {cas}: échec de pTVreg. Voir {log}.")
            return duree, False
        metadata = temp / "T50_registered.json"
        if metadata.is_file():
            config = json.loads(metadata.read_text(encoding="utf-8"))
            config.update(output=str(registered.resolve()), warp=str(flow.resolve()))
            metadata.write_text(json.dumps(config, indent=2), encoding="utf-8")
        for generated in temp.iterdir():
            generated.replace(dossier / generated.name)
    print(f"Case {cas}: recalage terminé en {duree / 60:.1f} min")
    return duree, True


def evaluer(ch, cas):
    """Renvoie un dict de métriques, ou lève une erreur claire."""
    dossier = ch.sortie / f"Case{cas}"
    fixe = nib.load(str(ch.volume(cas, "T00")))
    mobile = nib.load(str(ch.volume(cas, "T50")))
    reg = nib.load(str(dossier / "T50_registered.nii.gz"))
    flow_img = nib.load(str(dossier / "flow.nii.gz"))

    # Contrôle de la géométrie (l'histoire de l'en-tête !)
    if not np.allclose(fixe.affine, reg.affine, atol=1e-4):
        print(f"  ATTENTION Case {cas}: l'affine de l'image recalée n'est PAS celle de T00")
    if not np.allclose(fixe.affine, flow_img.affine, atol=1e-4):
        print(f"  ATTENTION Case {cas}: l'affine du champ n'est PAS celle de T00")

    flow = flow_img.get_fdata(dtype=np.float32)
    if flow.shape != (*fixe.shape, 3) or not np.isfinite(flow).all():
        raise ValueError(f"Forme du champ inattendue : {flow.shape} pour une image {fixe.shape}")

    p_fixe = np.loadtxt(ch.landmarks(cas, "T00")) - 1      # 1-based -> 0-based
    p_mobile = np.loadtxt(ch.landmarks(cas, "T50")) - 1
    tre_avant, tre_apres = calcul_tre(fixe.affine, mobile.affine, flow, p_fixe, p_mobile)
    jmin, jmed, jpct = stats_jacobien(calcul_jacobien(flow))
    return dict(
        tre_avant=tre_avant.mean(), tre_apres=tre_apres.mean(),
        tre_med=np.median(tre_apres), tre_p95=np.percentile(tre_apres, 95),
        tre_max=tre_apres.max(), jmin=jmin, jmed=jmed, jpct=jpct,
    )


# ----------------------------------------------------------------------------
# Programme principal
# ----------------------------------------------------------------------------

def lire_arguments(argv=None):
    p = argparse.ArgumentParser(description="Relancer pTVreg et mesurer TRE + Jacobien.")
    p.add_argument("--base-dir", type=Path, default=Path(os.getenv("LATIM_REGISTRATION_DIR", Path.home() / "registration")))
    p.add_argument("--ptvreg", default=None, help="chemin de l'exécutable ptvreg")
    p.add_argument("--cases", type=int, nargs="+", choices=range(1, 11), default=[6, 7, 8, 9, 10])
    p.add_argument("--variant", default="baseline",
                   help="nom du test. Presets : " + ", ".join(PRESETS))
    p.add_argument("--spacing", type=int)
    p.add_argument("--lambda_reg", type=float, nargs="+")
    p.add_argument("--iterations", type=int, nargs="+")
    p.add_argument("--clip", type=float, nargs=2, metavar=("MIN", "MAX"))
    p.add_argument("--masques", action="store_true",
                   help="utiliser les masques des poumons (créés par creer_masques.py)")
    p.add_argument("--diagnostic", action="store_true",
                   help="compare les 10 cas puis s'arrête")
    p.add_argument("--eval-only", action="store_true",
                   help="ne relance pas pTVreg, recalcule seulement TRE/Jacobien")
    p.add_argument("--results-root", type=Path, default=None,
                   help="dossier contenant CaseN/ à ÉVALUER seulement (lecture seule), "
                        "par ex. results_new")
    p.add_argument("--rerun", action="store_true", help="refaire même si déjà calculé")
    p.add_argument("--variants-dir", type=Path, help="dossier séparé pour les nouveaux calculs")
    p.add_argument("--metrics-csv", type=Path, help="CSV à écrire hors des résultats évalués")
    p.add_argument("--cpu", action="store_true", help="exécuter pTVreg sur CPU uniquement")
    p.add_argument("--reservation", type=Path, help="créneau et verrou de la station pour le GPU")
    args = p.parse_args(argv)
    if Path(args.variant).name != args.variant or args.variant in ("", ".", ".."):
        p.error("--variant attend un nom de dossier simple")
    if not (args.diagnostic or args.eval_only or args.results_root or args.cpu or args.reservation):
        p.error("Un calcul requiert --cpu ou --reservation")
    return args


def construire_params(args):
    surcharge = any(v is not None for v in
                    (args.spacing, args.lambda_reg, args.iterations, args.clip)
                    ) or args.masques
    if surcharge and args.variant in PRESETS:
        sys.exit(f"Tu changes des paramètres : donne un NOUVEAU nom à --variant "
                 f"(pas '{args.variant}'), pour ne pas mélanger les résultats.")
    params = dict(PRESETS.get(args.variant, PRESETS["baseline"]))
    if args.spacing is not None:
        params["spacing"] = args.spacing
    if args.lambda_reg is not None:
        params["lambda_reg"] = args.lambda_reg
    if args.iterations is not None:
        params["iterations"] = args.iterations
    params["clip"] = list(args.clip) if args.clip else None
    params["masques"] = bool(args.masques)
    return params


def main(argv=None):
    args = lire_arguments(argv)
    ch = Chemins(args.base_dir, args.variant, args.results_root, args.variants_dir, args.metrics_csv)
    if args.results_root:
        args.eval_only = True                  # on ne relance jamais pTVreg dans ce mode

    if args.diagnostic:
        diagnostic(ch)
        return

    if ch.csv.resolve().is_relative_to(ch.sortie.resolve()) and args.results_root:
        raise SystemExit("Écrire le CSV hors du dossier des volumes évalués.")
    params = None if args.eval_only else construire_params(args)
    print(f"Variante : {args.variant}\nCas : {args.cases}\n")
    if params is not None:
        print(f"Paramètres : {params}")

    ptvreg = None
    session = nullcontext()
    if not args.eval_only:
        ptvreg = trouver_ptvreg(args.ptvreg, args.base_dir)
        if not args.cpu:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from gpu import gpu_session

            session = gpu_session(args.reservation)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""

    with session as deadline:
        return traiter_cas(args, ch, params, ptvreg, deadline)


def traiter_cas(args, ch, params, ptvreg, deadline):
    if not args.eval_only:
        ch.sortie.mkdir(parents=True, exist_ok=True)
        params_file = ch.sortie / "params.json"
        if params_file.exists() and json.loads(params_file.read_text(encoding="utf-8")) != params:
            raise ValueError("Paramètres différents. Choisir un autre dossier ou nom de variante.")
        params_file.write_text(json.dumps(params, indent=2), encoding="utf-8")
    resume = []
    for cas in args.cases:
        print(f"\n========== CASE {cas} ==========")
        duree, ok = 0.0, True
        if not args.eval_only:
            duree, ok = lancer_recalage(ptvreg, ch, cas, params, args.rerun, args.cpu, deadline)
        metadata = ch.sortie / f"Case{cas}" / "T50_registered.json"
        stored = params
        if args.eval_only:
            stored = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
        base_csv = {
            "spacing": str(stored.get("spacing", "")),
            **{
                name: "-".join(map(str, stored[name])) if stored.get(name) is not None else ""
                for name in ("lambda_reg", "iterations", "clip")
            },
        }
        if not ok:
            maj_csv(ch.csv, cas, args.variant, status="echec", **base_csv)
            resume.append((cas, None))
            continue
        try:
            m = evaluer(ch, cas)
        except Exception as erreur:                      # noqa: BLE001
            print(f"Case {cas}: évaluation impossible : {erreur}")
            maj_csv(ch.csv, cas, args.variant, status="eval_impossible", **base_csv)
            resume.append((cas, None))
            continue
        maj_csv(
            ch.csv, cas, args.variant, **base_csv,
            tre_initial_mean_mm=fmt(m["tre_avant"]),
            tre_final_mean_mm=fmt(m["tre_apres"]),
            tre_final_median_mm=fmt(m["tre_med"]),
            tre_final_p95_mm=fmt(m["tre_p95"]),
            tre_final_max_mm=fmt(m["tre_max"]),
            jac_min=fmt(m["jmin"]), jac_median=fmt(m["jmed"]),
            jac_pct_nonpositive=fmt(m["jpct"]),
            status="evalue",
            **({"time_s": fmt(duree)} if duree else {}),
        )
        resume.append((cas, m))

    print(f"\n=== RÉSUMÉ ({args.variant}) ===")
    for cas, m in resume:
        if m is None:
            print(f"Case {cas:2d} | pas de résultat")
        else:
            print(f"Case {cas:2d} | TRE {m['tre_avant']:6.3f} -> {m['tre_apres']:6.3f} mm"
                  f" | J min {m['jmin']:7.3f} | % J<=0 : {m['jpct']:.4f}")
    print(f"\nCSV : {ch.csv}")
    return int(any(metrics is None for _, metrics in resume))


if __name__ == "__main__":
    sys.exit(main())
