"""Vérification des fichiers et de la couverture avant réservation du GPU."""

from collections import Counter

import numpy as np

from common import sha256
from scripts.mechanistic.storage import read_panel


def audit_dataset(root, examples, config):
    shapes, cases = {}, {}
    coverage = Counter()
    for row in examples:
        key, case, task = (row[k] for k in ("key","case","task"))
        path = root / row["target"]
        if sha256(path) != row["target_sha256"]:
            raise ValueError(f"Annotation du panneau modifiée {key}")
        if task == "alignment":
            visible = row["n_visible"] >= config["minimum_visible_landmarks"]
            if visible != (row.get("tre_visible_mm") is not None):
                raise ValueError(f"Support des repères visible incohérent {key}")
        with np.load(path,allow_pickle=False) as arrays:
            for i, frame in enumerate(row["frames"]):
                png = frame["candidate"]
                if png not in shapes:
                    panel = read_panel(root,png)
                    shapes[png] = (panel.height,panel.width)
                shape = shapes[png]
                ref = frame["reference"]
                if ref and ref not in shapes:
                    panel = read_panel(root,ref)
                    shapes[ref] = (panel.height,panel.width)
                mask, fold, focus = (arrays[f"{i}_{name}"] for name in ("roi","fold","focus"))
                if mask.shape != shape or focus.shape != shape or fold.shape != shape or (ref and shapes[ref] != shape):
                    raise ValueError(f"Dimensions d'image et de masque incompatibles {key}")
                if any(a.dtype != bool for a in (mask,fold,focus)) or bool(fold.any()) != frame["has_fold"]:
                    raise ValueError(f"Masque de Jacobien incohérent {key}")
        label = row["label"]
        if task == "folds" and label in {"positive","off_plane"}:
            if (label == "positive") != any(f["has_fold"] for f in row["frames"]):
                raise ValueError(f"Cible de visibilité incohérente {key}")
        tags = (task,row["regime"],label or ("tre_locale" if row["tre_visible_mm"] is not None else "tre_globale"))
        coverage[tags] += 1
        cases.setdefault(case,Counter())[tags] += 1
    print(f"Contrôle des préparations · {len(cases)} cas, {len(shapes)} panneaux intègres", flush=True)
    return dict(patients=len(cases),examples=len(examples),unique_panels=len(shapes),
                coverage={" / ".join(k):n for k,n in sorted(coverage.items())},
                per_patient={p:{" / ".join(k):n for k,n in sorted(c.items())} for p,c in cases.items()})
