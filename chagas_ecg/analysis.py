"""Turns saved predictions into tables, figures and results.md."""
import json
import logging
import pickle

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from . import metrics as M
from .config import LEADS
from .features import feature_group

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("chagas")
BASE, PROP, CTRL, SAMI = (f"dl_main_{t}" for t in ("bce", "reliability", "reliability_shuffled", "reliability_sami"))


def calibrated(cfg, ix):
    """name -> calibrated probability per record. Calibration sees CODE-15% validation only."""
    va, out = np.flatnonzero(ix.split == "val"), {}
    for f in sorted(cfg.dir("predictions").glob("*.json")):
        raw = np.load(f.with_suffix(".npy"))
        ok = np.isfinite(raw)
        p = np.full(len(raw), np.nan)
        p[ok] = M.fit_platt(ix.y.to_numpy()[va], raw[va])(raw[ok])
        out[f.stem] = p
    return out


def _source_probe(cfg, ix, F):
    """Can acquisition traits alone tell the datasets, or the labels, apart?"""
    import lightgbm as lgb
    rng = np.random.default_rng(cfg.seed)
    sig = [c for c in ix.columns if c.startswith("sig_")]
    ecg = [c for c in F.columns if feature_group(c) != "demo"]
    y = ix.y.to_numpy()
    code, sami = (ix.source == "code15").to_numpy() & (ix.split == "train").to_numpy(), (ix.source == "samitrop").to_numpy()

    def cv(X, t, g):
        s = np.zeros(len(t))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=cfg.seed).split(X, t, g):
            m = lgb.LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=.05, verbose=-1, n_jobs=cfg.num_workers)
            s[b] = m.fit(X[a], t[a]).predict_proba(X[b])[:, 1]
        return roc_auc_score(t, s)

    rows = []
    a = np.flatnonzero(code & (y == 1))
    b = np.flatnonzero(sami)
    neg = rng.permutation(np.flatnonzero(code & (y == 0)))[:10 * len(a)]
    for q, i, t in [("source: SaMi-Trop vs CODE positives", np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))]),
                    ("label within CODE-15%", np.r_[a, neg], np.r_[np.ones(len(a)), np.zeros(len(neg))])]:
        for n, X in [("acquisition signature", ix[sig].to_numpy(np.float32)), ("60 Hz power only", ix[["sig_60hz"]].to_numpy(np.float32)),
                     ("band-passed ECG features", F[ecg].to_numpy(np.float32))]:
            rows.append(dict(question=q, inputs=n, n=len(i), cv_roc_auc=cv(X[i], t.astype(int), ix.patient_id.to_numpy()[i])))
    return pd.DataFrame(rows)


def run(cfg, ix, F):
    T, G = cfg.dir("tables"), cfg.dir("figures")
    P = calibrated(cfg, ix)
    info = {n: json.loads((cfg.dir("predictions") / f"{n}.json").read_text()) for n in P}
    y, sp = ix.y.to_numpy(), ix.split.to_numpy()
    va, te = np.flatnonzero(sp == "val"), np.flatnonzero(sp == "test")
    sev, sall = np.flatnonzero(sp == "sami_eval"), np.flatnonzero(ix.source == "samitrop")
    cap = cfg.capacity
    boot = M.PatientBootstrap(y[te], ix.patient_id.to_numpy()[te], cfg.n_boot, cap, cfg.seed)
    pid = pd.Series(ix.patient_id.to_numpy()[te])
    draws, main, ops, sami = {}, [], [], []
    names = ("roc_auc", "pr_auc", "tpr_at_capacity")
    for n, p in P.items():
        r = dict(model=n, val_pr_auc=M.ranking(y[va], p[va], cap)["pr_auc"], **M.ranking(y[te], p[te], cap))
        if n != "ml_dummy":
            draws[n] = {k: boot.draws(p[te], k) for k in names}
            for k in names:
                r[k + "_lo"], r[k + "_hi"] = boot.ci(draws[n][k])
        g = pd.DataFrame(dict(y=y[te], p=p[te])).groupby(pid.to_numpy()).agg(y=("y", "max"), p=("p", "mean"))
        r.update({f"patient_{k}": v for k, v in M.ranking(g.y.to_numpy(), g.p.to_numpy(), cap).items()})
        r.update({k: info[n].get(k) for k in ("train_s", "infer_ms_per_record", "size_mb")})
        main.append(r)
        for tn, t in M.thresholds(y[va], p[va], cap).items():
            ops.append(dict(model=n, operating_point=tn, **M.at_threshold(y[te], p[te], t)))
            # Positive-only cohort: capture rate only. Specificity and AUC are undefined here.
            for cn, c in [("all", sall), ("held-out half", sev)]:
                if np.isfinite(p[c]).all() and n != "ml_dummy":
                    k = int((p[c] >= t).sum())
                    lo, hi = M.wilson(k, len(c))
                    sami.append(dict(model=n, cohort=cn, operating_point=tn, n=len(c), captured=k, capture_rate=k / len(c),
                                     lo=lo, hi=hi, median_risk=float(np.median(p[c])),
                                     code_test_flagged=float((p[te] >= t).mean())))
    main = pd.DataFrame(main).sort_values("val_pr_auc", ascending=False)
    ops, sami = pd.DataFrame(ops), pd.DataFrame(sami)
    main.to_csv(T / "code_test_ranking.csv", index=False)
    ops.to_csv(T / "code_test_operating_points.csv", index=False)
    sami.to_csv(T / "samitrop_capture.csv", index=False)

    # paired comparisons fixed in advance
    pairs = [(PROP, BASE), (PROP, CTRL), (SAMI, PROP), ("dl_main_patient_soft", BASE), (BASE, "ml_lightgbm"), ("ml_lightgbm+demo", "ml_lightgbm")]
    cmp = []
    for a, b in pairs:
        if a in draws and b in draws:
            for k in ("pr_auc", "tpr_at_capacity"):
                d = draws[a][k] - draws[b][k]
                pt = main.set_index("model")[k]
                lo, hi = boot.ci(d)
                cmp.append(dict(a=a, b=b, metric=k, difference=pt[a] - pt[b], lo=lo, hi=hi, p=boot.p_value(d)))
    cmp = pd.DataFrame(cmp)
    if len(cmp):
        cmp["p_holm"] = M.holm(cmp.p)
    cmp.to_csv(T / "paired_comparisons.csv", index=False)

    probe = _source_probe(cfg, ix, F)
    probe.to_csv(T / "source_probe.csv", index=False)

    best = main.model.iloc[0]       # chosen on validation data
    p = P[best]
    rows, age = [], ix.age.to_numpy()[te]
    male = ix.is_male.to_numpy()[te] > .5
    for n, m in {"female": ~male, "male": male, "age <40": age < 40, "age 40-59": (age >= 40) & (age < 60), "age 60+": age >= 60}.items():
        if y[te][m].sum() >= 20:
            rows.append(dict(subgroup=n, n=int(m.sum()), positives=int(y[te][m].sum()), **M.ranking(y[te][m], p[te][m], cap)))
        else:
            rows.append(dict(subgroup=n, n=int(m.sum()), positives=int(y[te][m].sum())))
    sub = pd.DataFrame(rows)
    sub.to_csv(T / "subgroups.csv", index=False)

    f, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    for n in dict.fromkeys([best, BASE, PROP, "ml_lightgbm", "ml_logreg"]):
        if n in P:
            a, b, _ = roc_curve(y[te], P[n][te])
            ax[0].plot(a, b, label=n)
            b, a, _ = precision_recall_curve(y[te], P[n][te])
            ax[1].plot(a, b, label=n)
    ax[0].plot([0, 1], [0, 1], "k:", lw=1), ax[1].axhline(y[te].mean(), c="k", ls=":", lw=1)
    ax[0].set(title="ROC, CODE-15% test (weak labels)", xlabel="1 - specificity", ylabel="sensitivity")
    ax[1].set(title="Precision-recall", xlabel="recall", ylabel="precision"), ax[1].legend(fontsize=7)
    q = pd.qcut(p[te], 10, duplicates="drop") if len(np.unique(p[te])) > 10 else np.zeros(len(te))
    c = pd.DataFrame(dict(y=y[te], p=p[te])).groupby(np.asarray(q.codes if hasattr(q, "codes") else q)).mean()
    ax[2].plot(c.p, c.y, "o-"), ax[2].plot([0, c.p.max()], [0, c.p.max()], "k:", lw=1)
    ax[2].set(title=f"Calibration: {best}", xlabel="mean predicted risk", ylabel="observed fraction")
    bins = np.linspace(-8, 4, 60)
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    for n, i in [("CODE self-reported negative", te[y[te] == 0]), ("CODE self-reported positive", te[y[te] == 1]), ("SaMi-Trop held-out", sev)]:
        ax[3].hist(lg[i], bins, density=True, histtype="step", label=n)
    ax[3].set(title="Risk score (logit)"), ax[3].legend(fontsize=7)
    f.tight_layout(), f.savefig(G / "evaluation.png", dpi=150), plt.close(f)

    # TreeSHAP values, computed by LightGBM itself
    m = pickle.loads((cfg.dir("models") / "ml_lightgbm.pkl").read_bytes())
    pick = np.sort(np.random.default_rng(cfg.seed).permutation(te)[:5000])
    X = F[m["columns"]].to_numpy(np.float32)
    sv = m["model"].booster_.predict(X[pick], pred_contrib=True)[:, :-1]
    imp = pd.DataFrame(dict(feature=m["columns"], mean_abs_shap=np.abs(sv).mean(0))).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(T / "shap_importance.csv", index=False)
    f, ax = plt.subplots(figsize=(7, 6))
    ax.barh(imp.feature[:20][::-1], imp.mean_abs_shap[:20][::-1]), ax.set(title="LightGBM: mean |SHAP|, CODE-15% test")
    f.tight_layout(), f.savefig(G / "shap.png", dpi=150), plt.close(f)

    rob = ig = None
    dl = [n for n in P if n.startswith("dl_") and "+demo" not in n and "_sami" not in n]
    if dl:
        rob, ig = _deep_extra(cfg, ix, max(dl, key=lambda n: info[n]["val_pr_auc"]), info, y, te, T, G)
    _report(cfg, main, ops, sami, cmp, probe, sub, rob, ig, best)
    return main


def _deep_extra(cfg, ix, name, info, y, te, T, G):
    import torch
    from . import deep
    rng = np.random.default_rng(cfg.seed)
    rid = f"{name}_s{info[name]['runs'][0]['seed']}"
    net, prep = deep.load(cfg, rid)
    data = deep.Data(cfg, ix)
    pos, neg = te[y[te] == 1], te[y[te] == 0]
    i = np.sort(np.r_[pos, rng.permutation(neg)[:max(0, cfg.robustness_max_records - len(pos))]])
    t = torch.arange(cfg.n_samples, device=deep.DEVICE) / cfg.fs

    def add(freq, k):   # amplitude relative to the record's own standard deviation
        return lambda x: x + k * x.std((1, 2), keepdim=True) * torch.sin(2 * np.pi * freq * t)[None, :, None]

    def drop(leads):
        k = torch.ones(12, device=deep.DEVICE)
        k[leads] = 0
        return lambda x: x * k

    tests = {"clean": None, "baseline wander 0.3 Hz x1": add(.3, 1.), "powerline 60 Hz x0.5": add(60, .5),
             "white noise x0.3": lambda x: x + .3 * x.std((1, 2), keepdim=True) * torch.randn_like(x),
             "limb leads missing": drop(list(range(6))), "chest leads missing": drop(list(range(6, 12)))}
    tests.update({f"{LEADS[k]} missing": drop([k]) for k in range(12)})
    torch.manual_seed(cfg.seed)
    rows = []
    for n, c in tests.items():
        z = 1 / (1 + np.exp(-deep.predict(net, data, i, cfg, prep, c)))
        rows.append(dict(model=rid, condition=n, **{k: v for k, v in M.ranking(y[i], z, cfg.capacity).items() if k != "brier"}))
    rob = pd.DataFrame(rows)
    rob.to_csv(T / "robustness.csv", index=False)

    s = deep.predict(net, data, pos, cfg, prep)
    j = pos[np.argsort(-s)[:cfg.ig_records]]
    att, err, xs = [], [], []
    for a in range(0, len(j), 16):
        c = j[a:a + 16]
        x = deep.preprocess(torch.from_numpy(data.store.get(c)).to(deep.DEVICE), cfg.fs, prep)
        q, e = deep.integrated_gradients(net, x, None)
        att.append(q), err.append(e), xs.append(x.cpu().numpy())
    att, err, xs = np.concatenate(att), np.concatenate(err), np.concatenate(xs)
    lead = np.abs(att).sum(-1)
    lead = (lead / lead.sum(1, keepdims=True)).mean(0)
    pd.DataFrame(dict(lead=LEADS, share=lead)).to_csv(T / "ig_lead_share.csv", index=False)
    f, ax = plt.subplots(1, 2, figsize=(15, 6), width_ratios=[1, 3])
    ax[0].barh(LEADS[::-1], lead[::-1]), ax[0].set(title="Integrated Gradients: share per lead")
    tt, a0 = np.arange(cfg.n_samples) / cfg.fs, att[0]
    v = np.percentile(np.abs(a0), 99.5) + 1e-9
    for k in range(12):
        ax[1].scatter(tt, xs[0][k] / 6 - k, c=a0[k], cmap="coolwarm", vmin=-v, vmax=v, s=3)
    ax[1].set(title="Highest-scored test positive (red raises the score)", yticks=-np.arange(12), xlabel="s")
    ax[1].set_yticklabels(LEADS)
    f.tight_layout(), f.savefig(G / "integrated_gradients.png", dpi=150), plt.close(f)
    return rob, dict(model=rid, median_completeness_error=float(np.median(err)), n=len(j))


def _report(cfg, main, ops, sami, cmp, probe, sub, rob, ig, best):
    def tab(d, cols=None):
        return "```\n" + (d if cols is None else d[cols]).to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n```\n"

    verdict = "Not decided: the proposed model, its baseline and the shuffled control are not all trained yet."
    if len(cmp):
        c = cmp[(cmp.metric == "pr_auc") & (cmp.a == PROP)]
        if len(c) == 2:
            good = (c.lo > 0).all() and (c.p_holm < .05).all()
            verdict = ("Supported: the reliability-weighted model beats both the BCE baseline and the shuffled-weight control "
                       "(both 95% intervals above 0 and both Holm-adjusted p < 0.05)." if good else
                       "NOT supported: at least one comparison fails (95% interval above 0 and Holm-adjusted p < 0.05). Report this as a negative "
                       "result, or revise the research question.")
    mode = "" if cfg.work.joinpath("SYNTHETIC").exists() is False else \
        "> **SYNTHETIC DATA. Software test only; the numbers mean nothing.**\n\n"
    cols = ["model", "val_pr_auc", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "roc_auc_lo", "roc_auc_hi",
            "tpr_at_capacity", "tpr_at_capacity_lo", "tpr_at_capacity_hi", "brier"]
    main = main.reindex(columns=list(dict.fromkeys([*main.columns, *cols])))
    o = ops[ops.model == best]
    s = sami[(sami.cohort == "held-out half") & sami.operating_point.isin(["top5pct", "spec95"])] if len(sami) else sami
    out = [f"# Results\n\n{mode}CODE-15% labels are self-reported, so section 1 measures agreement with weak labels, not "
           "diagnostic accuracy. Intervals: 95% patient-level bootstrap.\n",
           f"## 1. CODE-15% test, ordered by validation PR-AUC\n{tab(main, cols)}",
           f"## 2. Operating points of `{best}` (thresholds from validation)\n{tab(o)}",
           "## 3. SaMi-Trop: share of confirmed positives captured\nPositive-only cohort, so no specificity or AUC. "
           f"`dl_main_reliability_sami` saw the other half of SaMi-Trop in training.\n{tab(s)}",
           f"## 4. Paired comparisons (Holm-adjusted)\n{tab(cmp)}\n**Proposed method:** {verdict}\n",
           "## 5. Source confounding\nHigh AUC in the first question means the datasets are recognisable, so a SaMi-Trop gain "
           f"after SaMi-assisted training may reflect the source, not the disease.\n{tab(probe)}",
           f"## 6. Subgroups of `{best}` (metrics need at least 20 positives)\n{tab(sub)}"]
    if rob is not None:
        out.append("## 7. Robustness\nAll test positives plus sampled negatives, so compare rows here only with each other."
                   f"\n{tab(rob)}\nIntegrated Gradients: {ig}. Attributions describe the model, not biological causes.\n")
    (cfg.dir() / "results.md").write_text("\n".join(out))
