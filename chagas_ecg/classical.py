"""Feature-based models, out-of-fold predictions and label-reliability weights."""
import json
import logging
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import feature_group

log = logging.getLogger("chagas")


def score(m, X):
    """Unbounded score that keeps the ranking."""
    if hasattr(m, "decision_function"):
        return m.decision_function(X)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def zoo(cfg, ratio):
    n, s, j = cfg.n_estimators, cfg.seed, cfg.num_workers
    prep = lambda m: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)  # noqa: E731
    imp = lambda m: make_pipeline(SimpleImputer(strategy="median"), m)  # noqa: E731
    sq = float(np.sqrt(ratio))
    gb = [dict(num_leaves=15, learning_rate=.03, w=sq), dict(num_leaves=31, learning_rate=.03, w=1.),
          dict(num_leaves=31, learning_rate=.03, w=ratio)]
    # name -> (constructor, candidate settings). The class weight is part of the search.
    return {
        "dummy": (lambda: prep(DummyClassifier()), [{}]),
        "logreg": (lambda C: prep(LogisticRegression(C=C, class_weight="balanced", max_iter=300)),
                   [dict(C=c) for c in (.001, .01, .1)]),
        "linear_svm": (lambda a: prep(SGDClassifier(loss="hinge", alpha=a, class_weight="balanced",
                                                    average=True, random_state=s)), [dict(a=a) for a in (1e-4, 1e-3, 1e-2)]),
        "random_forest": (lambda leaf: imp(RandomForestClassifier(
            n, min_samples_leaf=leaf, class_weight="balanced_subsample", max_samples=.5, n_jobs=j, random_state=s)),
            [dict(leaf=5), dict(leaf=20)]),
        "extra_trees": (lambda leaf: imp(ExtraTreesClassifier(
            n, min_samples_leaf=leaf, class_weight="balanced", n_jobs=j, random_state=s)), [dict(leaf=5), dict(leaf=20)]),
        "xgboost": (lambda num_leaves, learning_rate, w: XGBClassifier(
            n_estimators=n, max_leaves=num_leaves, max_depth=0, grow_policy="lossguide", tree_method="hist",
            learning_rate=learning_rate, subsample=.8, colsample_bytree=.5, reg_lambda=5, scale_pos_weight=w,
            n_jobs=j, random_state=s), gb),
        "lightgbm": (lambda num_leaves, learning_rate, w: lgb.LGBMClassifier(
            n_estimators=n, num_leaves=num_leaves, learning_rate=learning_rate, subsample=.8, subsample_freq=1,
            colsample_bytree=.5, reg_lambda=5, min_child_samples=40, scale_pos_weight=w, n_jobs=j,
            random_state=s, verbose=-1), gb),
    }


def save_predictions(cfg, ix, name, raw, extra):
    """raw: score per record, NaN where the record was used for training."""
    np.save(cfg.dir("predictions") / f"{name}.npy", raw.astype(np.float64))
    (cfg.dir("predictions") / f"{name}.json").write_text(json.dumps(extra, indent=2, default=float))


def run(cfg, ix, F, deadline=None):
    rng = np.random.default_rng(cfg.seed)
    tr = np.flatnonzero(ix.split == "train")
    ev = np.flatnonzero(ix.split != "train")
    y, fold = ix.y.to_numpy(), ix.fold.to_numpy()
    ratio = (y[tr] == 0).sum() / max(1, y[tr].sum())
    # Tuning uses every training positive and a random part of the training negatives.
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    sub = np.sort(np.r_[pos, rng.permutation(neg)[:max(1000, cfg.tune_max_records - len(pos))]])
    ecg = [c for c in F.columns if feature_group(c) != "demo"]
    settings = [(n, cols, tag) for n in zoo(cfg, ratio) for cols, tag in
                ([(ecg, "")] if n != "lightgbm" else [(ecg, ""), (list(F.columns), "+demo")])]
    settings += [("lightgbm", [c for c in ecg if feature_group(c) == g], f"_only_{g}")
                 for g in ("time", "freq", "wave", "morph")]
    best_cfg = {}
    for name, cols, tag in settings:
        full = f"ml_{name}{tag}"
        done = cfg.dir("predictions") / f"{full}.json"
        if done.exists():
            best_cfg.setdefault(name, json.loads(done.read_text())["params"])
            continue
        if deadline and time.time() > deadline:
            return False
        make, grid = zoo(cfg, ratio)[name]
        X = F[cols].to_numpy(np.float32)
        t0, cv = time.time(), []
        if name in best_cfg:
            grid = [best_cfg[name]]     # ablations reuse the tuned settings
        if len(grid) > 1:
            for g in grid:
                a = []
                for k in range(cfg.n_folds):
                    te = sub[fold[sub] == k]
                    m = make(**g).fit(X[sub[fold[sub] != k]], y[sub[fold[sub] != k]])
                    a.append(average_precision_score(y[te], score(m, X[te])))
                cv.append((float(np.mean(a)), float(np.std(a))))
            g = grid[int(np.argmax([c[0] for c in cv]))]
        else:
            g = grid[0]
        best_cfg.setdefault(name, g)
        t1 = time.time()
        m = make(**g).fit(X[tr], y[tr])
        t2 = time.time()
        raw = np.full(len(ix), np.nan)
        raw[ev] = score(m, X[ev])
        t3 = time.time()
        blob = pickle.dumps(dict(model=m, columns=cols))
        (cfg.dir("models") / f"{full}.pkl").write_bytes(blob)
        save_predictions(cfg, ix, full, raw, dict(
            params=g, cv_pr_auc=cv, tune_s=t1 - t0, train_s=t2 - t1, infer_ms_per_record=1e3 * (t3 - t2) / len(ev),
            size_mb=len(blob) / 1e6))
        log.info("%s trained in %.0f s (tuning %.0f s)", full, t2 - t1, t1 - t0)
    reliability(cfg, ix, F[ecg].to_numpy(np.float32), zoo(cfg, ratio)["lightgbm"][0], best_cfg["lightgbm"])
    return True


def reliability(cfg, ix, X, make, params):
    """Weight in [floor, 1] for each training label, from OUT-OF-FOLD scores of the feature model.

    Following the confident-learning idea: a self-reported positive that looks unlike the other positives,
    or a self-reported negative that scores as high as a typical positive, is trusted less. Labels are never
    changed. Validation, test and SaMi-Trop records play no part.
    """
    path = cfg.dir() / "reliability.npy"
    if path.exists():
        return np.load(path)
    y, fold = ix.y.to_numpy(), ix.fold.to_numpy()
    tr = np.flatnonzero(ix.split == "train")
    s = np.full(len(ix), np.nan)
    for k in range(cfg.n_folds):
        a, b = tr[fold[tr] != k], tr[fold[tr] == k]
        # scores are ranked inside the fold so that folds are comparable
        s[b] = pd.Series(score(make(**params).fit(X[a], y[a]), X[b])).rank(pct=True).to_numpy()
    w = np.ones(len(ix), np.float32)
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    fl = cfg.reliability_floor
    w[pos] = fl + (1 - fl) * pd.Series(s[pos]).rank(pct=True).to_numpy()
    w[neg[s[neg] >= np.median(s[pos])]] = fl
    np.save(path, w)
    pd.DataFrame(dict(y=y[tr], weight=w[tr])).groupby("y").weight.describe().to_csv(
        cfg.dir("tables") / "reliability_weights.csv")
    return w
