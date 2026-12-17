"""Contrôles image-only HOG et convolution, sur les mêmes patients."""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from common import digest, read_json, sha256, write_json
from scripts.mechanistic.analyze import (
    actual,
    augment,
    csv_table,
    write_predictions,
)
from scripts.mechanistic.evaluation import (
    calibrate_binary,
    global_probes,
    inner_splits,
    outer_folds,
    summarize,
    within_auc,
)
from scripts.mechanistic.storage import atomic_npz, bind, read_panel

SIDE = 64
EPOCHS = (6, 12)


def image_pixels(root, key):
    im = read_panel(root, key).convert("L").resize((SIDE, SIDE), Image.Resampling.BOX)
    return np.asarray(im, dtype=np.float32) / 255


def hog(x):
    y = ndimage.sobel(x, axis=0)
    z = ndimage.sobel(x, axis=1)
    norm = np.hypot(y, z)
    angle = np.floor(np.mod(np.arctan2(y, z), np.pi) * (8/np.pi)).astype(int) % 8
    cells = np.stack([((angle == i)*norm).reshape(8, 8, 8, 8).sum(axis=(1,3))
                      for i in range(8)], axis=-1)
    return (cells / (np.linalg.norm(cells, axis=-1, keepdims=True) + .01)).ravel()


def cnn_predictions(torch, X, y, training, testing, kind, seed):
    nn = torch.nn
    torch.manual_seed(seed)
    network = nn.Sequential(
        nn.Conv2d(X.shape[1], 8, 5, padding=2, stride=2), nn.ReLU(), nn.AvgPool2d(2),
        nn.Conv2d(8, 12, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
        nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d((4,4)),
        nn.Flatten(), nn.Linear(256, 1),
    )
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001)
    loss = nn.BCEWithLogitsLoss() if kind == "binary" else nn.HuberLoss()
    rng = np.random.default_rng(seed)
    output = {}
    for epoch in range(1, max(EPOCHS)+1):
        network.train()
        for batch in np.array_split(rng.permutation(training), (len(training)+31)//32):
            optimizer.zero_grad()
            error = loss(network(X[batch]).squeeze(1), y[batch])
            error.backward()
            optimizer.step()
        if epoch in EPOCHS:
            network.eval()
            with torch.inference_mode():
                raw = torch.cat([network(X[testing[j:j+128]]).squeeze(1)
                                 for j in range(0,len(testing),128)])
                fitted = raw.sigmoid().numpy() if kind == "binary" else raw.clamp_min(0).numpy()
            output[epoch] = (fitted, {k: v.detach().numpy().copy() for k,v in network.state_dict().items()})
    return output


def cnn_folds(torch, examples, images, targets, kind, config, output):
    X = torch.from_numpy(images)
    y = torch.tensor(targets, dtype=torch.float32)
    patients = np.array([r["case"] for r in examples])
    predictions, details = [], []
    for case, train, test in outer_folds(examples, config):
        train_y, train_cases = targets[train], patients[train]
        if kind == "binary" and len(set(train_y)) < 2:
            continue
        oof = {n: np.full(len(train), np.nan) for n in EPOCHS}
        for ti, vi in inner_splits(train_cases, config):
            if kind == "binary" and len(set(train_y[ti])) < 2:
                continue
            result = cnn_predictions(torch, X, y, train[ti], train[vi], kind, config["seed"])
            for n, (values, _) in result.items():
                oof[n][vi] = values
        criteria = {}
        for n, scores in oof.items():
            good = np.isfinite(scores)
            criterion = None
            if good.any():
                criterion = (within_auc(train_y[good],scores[good],train_cases[good]) if kind == "binary"
                             else float(-np.mean(np.abs(scores[good]-train_y[good]))))
            criteria[n] = criterion
        epoch = max(EPOCHS, key=lambda n: criteria[n] if criteria[n] is not None else -np.inf)
        fitted, weights = cnn_predictions(torch, X, y, train, test, kind, config["seed"])[epoch]
        operating = calibrate_binary(train_y,oof[epoch],train_cases,config) if kind == "binary" else {}
        atomic_npz(output/f"case{case:02}.npz",weights)
        details.append(dict(test_case=case, train_cases=sorted(set(train_cases.tolist())), epochs=epoch,
                            inner=criteria, training_examples=len(train), test_examples=len(test), **operating))
        predictions.extend(dict(key=examples[i]["key"], case=case, actual=float(targets[i]), score=float(value),
                                threshold=operating.get("balanced_threshold"))
                           for i,value in zip(test,fitted,strict=True))
    return predictions, details


def load_torch():
    if site := os.environ.get("MECH_TORCH_SITE"):
        sys.path.append(site)
    try:
        import torch
    except (ImportError, OSError) as exc:
        return None, str(exc)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    return torch, None


def pixel_heads(output, dataset, examples, config):
    """Les baselines s'exécutent une fois pour la sélection, indépendamment du GPU."""
    data = [r for r in examples if r["regime"] == "controlled" and len(r["frames"]) == 1
            and (r["task"] != "folds" or not r.get("oracle_crop"))]
    stamp = dict(keys=digest([r["key"] for r in data]), code=sha256(Path(__file__)), config=config, side=SIDE)
    output.mkdir(parents=True, exist_ok=True)
    bind(output/"config.json",stamp)
    receipt = output/"bilan.json"
    if receipt.exists():
        return read_json(receipt)
    torch, error = load_torch()
    result = dict(resolution=SIDE, torch=torch.__version__ if torch else None, cnn_import_error=error, tasks={})
    by_key = {r["key"]: r for r in data}
    for task, target, kind, mode in (("alignment","tre_visible_mm","regression","paired"),
                                     ("folds","label","binary","single")):
        rows = [r for r in data if r["task"] == task and actual(r,target) is not None]
        if not rows:
            continue
        directory = output/task
        directory.mkdir(exist_ok=True)
        done = directory/"done.json"
        if done.exists():
            result["tasks"][task] = read_json(done)
            continue
        keys = ["candidate","reference"] if mode == "paired" else ["candidate"]
        images = np.stack([[image_pixels(dataset,r["frames"][0][role]) for role in keys] for r in rows])
        values = np.array([actual(r,target) for r in rows])
        hog_rows = [dict(**r,candidate=hog(im[0]),reference=hog(im[1]) if len(im)>1 else None)
                    for r,im in zip(rows,images,strict=True)]
        p, log = global_probes(hog_rows,target,mode,"raw_linear",config,
                              save=lambda c,w: atomic_npz(directory/"hog"/f"case{c:02}.npz",w))
        cnn, cnn_log = cnn_folds(torch,rows,images,values,kind,config,directory/"cnn") if torch else ([],[])
        info, stored = {}, []
        for name, preds, folds in (("hog_ridge_logistic",p,log),("cnn",cnn,cnn_log)):
            records = [augment(v,by_key[v["key"]],task,"pixels_panel_64",mode,name,target,
                               probability=kind=="binary",calibrated=kind=="regression") for v in preds]
            scopes = {"all": records}
            if task == "folds":
                scopes["hard_negative"] = [v for v in records if v["label"] != "witness"]
            info[name] = {scope: summarize(values,kind,config) for scope,values in scopes.items()}
            write_json(directory/f"{name}_folds.json",folds)
            stored.extend(records)
        write_predictions(directory/"predictions.jsonl.gz",stored)
        csv_table(directory/"predictions.csv",stored)
        write_json(done,info)
        result["tasks"][task] = info
    write_json(receipt,result)
    return result
