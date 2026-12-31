"""Metrics for a rare-positive screening task, with patient-level bootstrap intervals."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)


_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 1.x and 2.x


def tpr_at_capacity(y, s, frac=0.05, w=None):
    """Challenge score: recall when only the top `frac` can be tested (expected value under ties)."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pos = (w * y).sum()
    if pos == 0:
        return np.nan
    cap = int(frac * w.sum())
    if cap == 0:
        return 0.0
    o = np.argsort(-s, kind="stable")
    th = s[o][min(np.searchsorted(np.cumsum(w[o]), cap), len(o) - 1)]
    above, tie = s > th, s == th
    share = (cap - w[above].sum()) / w[tie].sum()
    return float(((w * y)[above].sum() + share * (w * y)[tie].sum()) / pos)


def fit_platt(y_val, s_val):
    """Calibrate raw scores (logits or margins) on validation data only."""
    y_val, s_val = np.asarray(y_val), np.asarray(s_val, float)
    sd = s_val.std()
    if sd < 1e-9:
        c = float(np.mean(y_val))
        return lambda s: np.full(len(s), c)
    mu = s_val.mean()
    m = LogisticRegression(C=1e3).fit(((s_val - mu) / sd)[:, None], y_val)
    if m.coef_[0, 0] <= 0:   # never flip the ranking of an uninformative model
        c = float(np.mean(y_val))
        return lambda s: c + 1e-6 * np.tanh((np.asarray(s) - mu) / sd)
    # float64: a saturated float32 sigmoid would create artificial ties
    return lambda s: m.predict_proba(((np.asarray(s, float) - mu) / sd)[:, None])[:, 1]


def thresholds(y_val, p_val, cap=0.05):
    """Operating points, all chosen on CODE-15% validation data."""
    neg = p_val[y_val == 0]
    cand = np.unique(np.quantile(p_val, np.linspace(0.5, 0.999, 200)))
    f1 = [f1_score(y_val, p_val >= t, zero_division=0) for t in cand]
    return {f"top{int(cap * 100)}pct": float(np.quantile(p_val, 1 - cap)),
            "spec90": float(np.quantile(neg, 0.90)), "spec95": float(np.quantile(neg, 0.95)),
            "maxF1": float(cand[int(np.argmax(f1))])}


def ranking(y, p, cap=0.05):
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                tpr_at_capacity=tpr_at_capacity(y, p, cap), brier=brier_score_loss(y, p))


def at_threshold(y, p, t):
    h = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(threshold=t, tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y),
                precision=tp / max(tp + fp, 1), sensitivity=se, specificity=sp,
                f1=f1_score(y, h, zero_division=0), macro_f1=f1_score(y, h, average="macro", zero_division=0),
                balanced_accuracy=(se + sp) / 2, mcc=matthews_corrcoef(y, h))


class PatientBootstrap:
    """Resamples patients, not recordings. The same draws are reused, so comparisons are paired."""
    def __init__(self, y, groups, n_boot=500, cap=0.05, seed=0):
        self.y, self.cap = np.asarray(y), cap
        rng = np.random.default_rng(seed)
        _, g = np.unique(groups, return_inverse=True)
        n = g.max() + 1
        self.w = []
        while len(self.w) < n_boot:
            w = np.bincount(rng.integers(n, size=n), minlength=n)[g]
            if 0 < (w * self.y).sum() < w.sum():
                self.w.append(w)

    def draws(self, p, name):
        if name == "tpr_at_capacity":
            return np.array([tpr_at_capacity(self.y, p, self.cap, w) for w in self.w])
        o = np.argsort(-p, kind="stable")          # sort once, then only re-weight
        end = np.r_[np.flatnonzero(np.diff(p[o])), len(p) - 1]     # last record of each tied group
        out = []
        for w in self.w:
            tp, al = np.cumsum((w * self.y)[o])[end], np.cumsum(w[o])[end]
            fp = al - tp
            if name == "roc_auc":
                out.append(_trapz(np.r_[0, tp], np.r_[0, fp]) / (tp[-1] * fp[-1]))
            else:
                out.append((np.diff(np.r_[0, tp]) * tp / np.maximum(al, 1)).sum() / tp[-1])
        return np.array(out)

    @staticmethod
    def ci(d):
        return tuple(np.quantile(d, [.025, .975]))

    @staticmethod
    def p_value(diff):
        n = len(diff)
        return float(min(1.0, 2 * min((np.sum(diff <= 0) + 1) / (n + 1), (np.sum(diff >= 0) + 1) / (n + 1))))


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1)
    return out
