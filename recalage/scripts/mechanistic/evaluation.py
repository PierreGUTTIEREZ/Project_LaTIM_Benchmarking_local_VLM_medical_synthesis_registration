"""Probes gelés, validation externe par patient et métriques appariées."""

import warnings
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from scripts.mechanistic.features import sketch

POSITIVE, NEGATIVE = "positive", ("witness", "hard_negative")


def mean_present(xs):
    a = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else None


def grouped(rows, key):
    result = defaultdict(list)
    for r in rows:
        result[key(r)].append(r)
    return result


def outer_folds(rows, config, family_holdout=None):
    patient = np.array([r["case"] for r in rows])
    family = np.array([r["family"] for r in rows])
    original = np.array([r.get("resolution_px") is None for r in rows], dtype=bool)
    for case in config["test_cases"]:
        train = (patient != case) & original
        test = patient == case
        if family_holdout is not None:
            train &= family != family_holdout
            test &= family == family_holdout
        ti, vi = np.flatnonzero(train), np.flatnonzero(test)
        if len(ti) and len(vi):
            assert not set(patient[ti]).intersection(patient[vi])
            yield case, ti, vi


def inner_splits(patient, config):
    n = min(config["inner_group_folds"], len(np.unique(patient)))
    if n < 2:
        return []
    return list(GroupKFold(n_splits=n).split(np.zeros(len(patient)), groups=patient))


def predictor(kind, capacity, param, seed):
    if kind == "binary":
        if capacity == "nonlinear":
            return MLPClassifier(hidden_layer_sizes=(32,), alpha=param, batch_size=64,
                                 max_iter=80, random_state=seed)
        return LogisticRegression(C=param, max_iter=150, solver="lbfgs")
    if capacity == "nonlinear":
        return MLPRegressor(hidden_layer_sizes=(32,), alpha=param, batch_size=64,
                            max_iter=100, random_state=seed)
    return Ridge(alpha=param, solver="lsqr")


def train(X, y, kind, capacity, param, seed, weight=None):
    scaler = StandardScaler()
    design = scaler.fit_transform(X)
    model = predictor(kind, capacity, param, seed)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", ConvergenceWarning)
        if weight is None:
            model.fit(design, y)
        else:
            model.fit(design, y, sample_weight=weight)
    return scaler, model, sum(issubclass(m.category, ConvergenceWarning) for m in messages)


def predict(fit, X, kind):
    scaler, model, _ = fit
    data = scaler.transform(X)
    if kind == "binary":
        return model.predict_proba(data)[:, 1]
    return model.predict(data)


def checkpoint(fit):
    scaler, model, warnings_ = fit
    params = dict(mean=scaler.mean_, scale=scaler.scale_)
    if hasattr(model, "coefs_"):
        for i, (w, bias) in enumerate(zip(model.coefs_, model.intercepts_, strict=True)):
            params[f"w_{i}"], params[f"bias_{i}"] = w, bias
    else:
        params.update(w=model.coef_, bias=np.asarray(model.intercept_))
    return params, warnings_


def calibrate_binary(y, q, patients, config):
    """Seuil équilibré hors-fold interne, sans seuil bas FPR non résolu."""
    valid = np.isfinite(q)
    if len(set(y[valid])) < 2:
        return dict(balanced_threshold=.5, low_fpr={str(x): None for x in config["target_fpr"]})
    fpr, tpr, cuts = roc_curve(y[valid], q[valid], drop_intermediate=False)
    eligible = np.flatnonzero(np.isfinite(cuts))
    optimum = eligible[np.argmax(tpr[eligible]-fpr[eligible])]
    independent_neg = len(set(patients[valid & (y == 0)]))
    low = {}
    for rate in config["target_fpr"]:
        choices = eligible[fpr[eligible] <= rate]
        low[str(rate)] = (float(cuts[choices[np.argmax(tpr[choices])]])
                          if independent_neg >= np.ceil(1/rate) and len(choices) else None)
    return dict(balanced_threshold=float(cuts[optimum]), low_fpr=low, calibration_patients=int(len(set(patients[valid]))),
                calibration_negative_patients=independent_neg)


def within_auc(y, q, patients):
    vals = [roc_auc_score(y[g], q[g]) for p in set(patients)
            for g in [patients == p] if len(set(y[g])) == 2]
    return mean_present(vals)


def select_params(X, y, cases, kind, capacity, config):
    params = ((.01,) if capacity == "nonlinear" else (.1, 1.) if kind == "binary" else (.1, 10.))
    splits = inner_splits(cases, config)
    candidates = []
    for param in params:
        oof = np.full(y.shape, np.nan, dtype=float)
        for ti, vi in splits:
            if kind == "binary" and len(set(y[ti])) < 2:
                continue
            fit = train(X[ti], y[ti], kind, capacity, param, config["seed"])
            oof[vi] = predict(fit, X[vi], kind)
        valid = np.isfinite(oof)
        objective = (within_auc(y[valid], oof[valid], cases[valid]) if kind == "binary"
                     else float(-np.mean(np.abs(oof[valid]-y[valid]))) if valid.any() else None)
        candidates.append((param, objective, oof))
    chosen = max(candidates, key=lambda x: -np.inf if x[1] is None else x[1])
    return chosen, [dict(parameter=p, inner_metric=v) for p, v, _ in candidates]


def build_design(items, mode, representation, config):
    """Le design ne contient que des activations ou des pixels."""
    vectors = []
    for x in items:
        a = x["candidate"]
        b = x["reference"] if mode == "paired" else None
        if mode == "paired" and b is None:
            vectors.append(None)
            continue
        if representation in {"raw_linear", "raw_linear_controlled", "nonlinear"}:
            if representation != "raw_linear":
                a = sketch(a, config["spatial_features"], config["seed"])
                b = sketch(b, config["spatial_features"], config["seed"]) if b is not None else None
            if b is None:
                vector = a
            elif representation == "nonlinear":
                # This head includes a nonlinear feature map even before its MLP.
                vector = np.concatenate((a, b, np.abs(a-b), a*b))
            else:
                vector = np.concatenate((a, b))
        else:
            a = sketch(a, config["spatial_features"], config["seed"])
            b = sketch(b, config["spatial_features"], config["seed"])
            vector = np.concatenate((a-b, np.abs(a-b)))
        vectors.append(vector)
    return vectors


def global_probes(items, target, mode, representation, config, family=None, save=None, shuffled=False):
    kind = "binary" if target in {"label", "family_label"} else "regression"
    y = [x.get(target) for x in items]
    if target == "label":
        y = [int(label == POSITIVE) if label in (POSITIVE, *NEGATIVE) else None for label in y]
    if target in {"fold_mm3", "j_negative_integral"}:
        y = [v if x["label"] == POSITIVE else None for x, v in zip(items, y, strict=True)]
    design = build_design(items, mode, representation, config) if representation != "constant" else [np.ones(1)] * len(items)
    selected = [(r, x, v) for r, x, v in zip(items, design, y, strict=True) if x is not None and v is not None]
    if not selected or len({len(x) for _, x, _ in selected}) != 1:
        return [], []
    rows, X, y = zip(*selected, strict=True)
    X, y = np.stack(X), np.array(y)
    predictions, fits = [], []
    patient = np.array([d["case"] for d in rows])
    capacity = "nonlinear" if representation == "nonlinear" else "linear"
    for case, train_i, test_i in outer_folds(rows, config, family):
        ty, train_groups = y[train_i], patient[train_i]
        if shuffled:
            ty = ty.copy()
            rng = np.random.default_rng(np.random.SeedSequence((config["seed"], case)))
            blocks = grouped(list(range(len(train_i))),
                             lambda i: (rows[train_i[i]]["case"], rows[train_i[i]]["family"],
                                        rows[train_i[i]]["format"]))
            for block in blocks.values():
                ty[block] = rng.permutation(ty[block])
        if kind == "binary" and len(set(ty)) < 2:
            continue
        if representation == "constant":
            predictions_i = np.full(len(test_i), ty.mean())
            operating = dict(balanced_threshold=.5, low_fpr={str(k): None for k in config["target_fpr"]})
            saved = dict(constant=np.array(ty.mean()))
            trained = dict(parameter=None, convergence_warnings=0, inner_scores=[])
        else:
            (param, _, oof), inner = select_params(X[train_i], ty, train_groups, kind, capacity, config)
            fit = train(X[train_i], ty, kind, capacity, param, config["seed"])
            predictions_i = predict(fit, X[test_i], kind)
            operating = calibrate_binary(ty, oof, train_groups, config) if kind == "binary" else {}
            saved, warns = checkpoint(fit)
            trained = dict(parameter=param, convergence_warnings=warns, inner_scores=inner)
        if kind != "binary":
            predictions_i = np.maximum(0, predictions_i)
        if save is not None:
            save(case, saved)
        fits.append(dict(test_case=case, train_cases=sorted(set(train_groups.tolist())),
                         training_examples=len(train_i), test_examples=len(test_i), **trained, **operating))
        for j, score in zip(test_i, predictions_i, strict=True):
            predictions.append(dict(key=rows[j]["key"], case=case, actual=float(y[j]), score=float(score),
                                    threshold=operating.get("balanced_threshold")))
    return predictions, fits


def spatial_probes(items, mode, config, save=None):
    """Apprend une logistique par token, puis compare mean et top-k par panneau."""
    eligible = [r for r in items if r["label"] in (POSITIVE, *NEGATIVE) and r.get("grid") is not None
                and (mode != "paired" or r.get("grid_delta") is not None)]
    predictions, fits = [], []
    for case, ti, vi in outer_folds(eligible, config):
        train_vectors, train_labels = [], []
        for ix in ti:
            r = eligible[ix]
            rng = np.random.default_rng(np.random.SeedSequence((config["seed"], ix)))
            source = r["grid_delta"] if mode == "paired" else r["grid"]
            x = source[r["active"]]
            labels = r["localized"][r["active"]] > config["localization_presence_fraction"]
            for select in (np.flatnonzero(labels), np.flatnonzero(~labels)):
                if len(select):
                    use = rng.choice(select, min(25, len(select)), replace=False)
                    train_vectors.append(x[use])
                    train_labels.append(labels[use])
        if not train_labels:
            continue
        y, X = np.concatenate(train_labels), np.concatenate(train_vectors)
        if len(set(y)) != 2:
            continue
        counts = np.bincount(y)
        weights = len(y) / (2 * counts[y.astype(int)])
        fit = train(X, y, "binary", "linear", 1., config["seed"], weight=weights)
        values, warns = checkpoint(fit)
        if save is not None:
            save(case, values)
        fits.append(dict(test_case=case, train_cases=sorted({eligible[ix]["case"] for ix in ti}),
                         training_tokens=len(X), positive_tokens=int(y.sum()), fixed_threshold=.5,
                         convergence_warnings=warns))
        for ix in vi:
            r = eligible[ix]
            block = r["grid_delta"] if mode == "paired" else r["grid"]
            mask = r["active"]
            if not mask.any():
                continue
            p = predict(fit, block[mask], "binary")
            maps = np.zeros(mask.shape, dtype=np.float32)
            maps[mask] = p
            truth = r["localized"] > config["localization_presence_fraction"]
            order = np.sort(p)
            n = max(1, int(np.ceil(len(order) * config["top_fraction"])))
            predictions.append(dict(key=r["key"], case=case, actual=int(r["label"] == POSITIVE),
                                    score=float(order[-n:].mean()), pooled_mean=float(p.mean()),
                                    pooled_max=float(p.max()), maps=maps, threshold=.5,
                                    **localization(maps, mask, truth, r.get("pitch_mm"))))
    return predictions, fits


def localization(score, roi, truth, pitch):
    y, s = truth[roi], score[roi]
    result = dict(mapped_tokens=int(roi.sum()), positive_tokens=int(y.sum()), token_auprc=None,
                  dice=None, iou=None, pointing=None, peak_error_mm=None, false_areas=None)
    if not len(y):
        return result
    decision = s >= .5
    if y.any():
        overlap = int((decision & y).sum())
        result.update(dice=float(2*overlap / (y.sum()+decision.sum())),
                      iou=float(overlap / (y | decision).sum()), pointing=bool(y[np.argmax(s)]))
        if (~y).any():
            result["token_auprc"] = float(average_precision_score(y, s))
        p = np.argwhere(roi)[np.argmax(s)]
        if pitch:
            positions = np.argwhere(truth & roi)
            same_frame = positions[positions[:, 0] == p[0]]
            if same_frame.size:
                dist = (same_frame-p)[:, -2:] * np.asarray(pitch)[::-1]
                result["peak_error_mm"] = float(np.linalg.norm(dist, axis=1).min())
    else:
        from scipy.ndimage import label
        binary = np.zeros(roi.shape, dtype=bool)
        binary[roi] = decision
        result["false_areas"] = int(sum(label(frame)[1] for frame in binary))
    return result


def bootstrap_patients(values, config):
    scores = [v for _, v in sorted(values.items()) if v is not None and np.isfinite(v)]
    if not scores:
        return dict(mean=None, low=None, high=None, patients=0)
    x = np.asarray(scores)
    lo = hi = None
    if len(x) >= 2:
        rng = np.random.default_rng(config["seed"])
        draws = x[rng.integers(len(x), size=(config["bootstrap_replicates"], len(x)))].mean(axis=1)
        q = (1-config["confidence"])/2
        lo, hi = np.quantile(draws, (q, 1-q)).tolist()
    return dict(mean=float(x.mean()), low=lo, high=hi, patients=len(x))


def regression_metrics(rows, config):
    if not rows:
        return {}
    y, score = (np.array([r[k] for r in rows]) for k in ("actual", "score"))
    variable = len(set(y)) > 1 and len(set(score)) > 1
    right, wrong, tied, within = 0, 0, 0, []
    tolerance = config["tre_tie_mm"] if rows[0].get("target", "tre_visible_mm").startswith("tre_") else 0
    for group in grouped(rows, lambda r: tuple(r["parent"])).values():
        actuals = [r["actual"] for r in group]
        estimates = [r["score"] for r in group]
        if np.ptp(actuals) > tolerance and len(set(estimates)) > 1:
            within.append(float(spearmanr(actuals, estimates).statistic))
        for a, b in combinations(sorted(group, key=lambda r: r["actual"]), 2):
            if b["actual"] - a["actual"] <= tolerance + 1e-12:
                continue
            delta = b["score"] - a["score"]
            if np.isclose(delta, 0, atol=1e-8, rtol=0):
                tied += 1
            elif delta > 0:
                right += 1
            else:
                wrong += 1
    n = right + wrong + tied
    inverse = np.sum((y-y.mean())**2)
    quantitative = all(r.get("calibrated", True) for r in rows)
    return dict(mae=float(np.mean(abs(y-score))) if quantitative else None,
                rmse=float(np.sqrt(np.mean((y-score)**2))) if quantitative else None,
                r2=float(1-np.sum((y-score)**2)/inverse) if inverse and quantitative else None,
                spearman=float(spearmanr(y, score).statistic) if variable else None,
                spearman_within_pair=mean_present(within),
                kendall=float(kendalltau(y, score).statistic) if variable else None,
                ranking=(right+.5*tied)/n if n else None, right=right, wrong=wrong, tie=tied, pairs=n)


def binary_metrics(rows):
    if not rows:
        return {}
    y, score = (np.array([r[k] for r in rows]) for k in ("actual", "score"))
    thresholds = np.array([np.nan if r.get("threshold") is None else r["threshold"] for r in rows])
    valid = np.isfinite(thresholds)
    verdicts = score >= thresholds
    positive = y == 1
    tp, fn, fp, tn = (int(m.sum()) for m in
                      (valid & verdicts & positive, valid & ~verdicts & positive,
                       valid & verdicts & ~positive, valid & ~verdicts & ~positive))
    sens = tp/(tp+fn) if tp+fn else None
    spec = tn/(tn+fp) if tn+fp else None
    calibrated = all(r.get("probability", False) for r in rows)
    return dict(auroc=float(roc_auc_score(y, score)) if len(set(y))==2 else None,
                auprc=float(average_precision_score(y, score)) if len(set(y))==2 else None,
                prevalence=float(y.mean()), sensitivity=sens, specificity=spec,
                fpr=1-spec if spec is not None else None,
                balanced_accuracy=(sens+spec)/2 if sens is not None and spec is not None else None,
                brier=float(np.mean((y-score)**2)) if calibrated else None,
                tp=tp, fp=fp, fn=fn, tn=tn, positives=int(positive.sum()), negatives=int((~positive).sum()))


def summarize(rows, kind, config):
    f = binary_metrics if kind == "binary" else lambda r: regression_metrics(r, config)
    per_case = {k: f(r) for k, r in grouped(rows, lambda r: r["case"]).items()}
    metrics = list(dict.fromkeys(k for v in per_case.values() for k in v))
    binary_keys = {"auroc", "auprc", "sensitivity", "specificity", "fpr", "balanced_accuracy", "brier"}
    rank_keys = {"mae", "rmse", "r2", "spearman", "spearman_within_pair", "kendall", "ranking"}
    boot = {k: bootstrap_patients({p: v.get(k) for p, v in per_case.items()}, config)
            for k in metrics if k in binary_keys | rank_keys}
    intervals = {k: {field: b[field] for field in ("mean", "low", "high", "patients")} for k, b in boot.items()}
    return dict(examples=len(rows), patients=len(per_case), macro=intervals, micro=f(rows), per_patient=per_case)
