"""Hand-crafted ECG features, one row per record."""
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pywt
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

from .config import LEADS
from .data import SignalStore

log = logging.getLogger("chagas")
BANDS = {"0_5": (0.5, 5), "5_15": (5, 15), "15_40": (15, 40)}


def feature_group(name):
    return name.split("__")[0]   # time / freq / wave / morph / demo


def beats(x, fs):
    """R peaks from the summed squared slope over all leads (0.25 s refractory period)."""
    e = np.square(np.diff(x, axis=0)).sum(1)
    w = int(0.08 * fs)
    e = np.convolve(e, np.ones(w) / w, "same")
    pk, _ = find_peaks(e, height=0.3 * np.percentile(e, 99), distance=int(0.25 * fs))
    return pk


def extract(x, fs):
    """x: (T,12). Band-passed 0.5-40 Hz first, so mains noise cannot enter the features."""
    x = sosfiltfilt(butter(3, [0.5, 40], "bandpass", fs=fs, output="sos"), x, axis=0)
    f = {}

    def add(group, name, v):
        for l, a in zip(LEADS, v):
            f[f"{group}__{name}__{l}"] = a

    sd = x.std(0) + 1e-9
    add("time", "std", sd)
    add("time", "mav", np.abs(x).mean(0))
    add("time", "p01", np.percentile(x, 1, axis=0))
    add("time", "p99", np.percentile(x, 99, axis=0))
    add("time", "skew", skew(x, axis=0))
    add("time", "kurt", kurtosis(x, axis=0))
    fr, p = welch(x, fs, nperseg=2 * fs, axis=0)
    m = (fr >= 0.5) & (fr <= 40)
    q = p[m] / (p[m].sum(0) + 1e-12)
    add("freq", "entropy", -(q * np.log(q + 1e-12)).sum(0) / np.log(m.sum()))
    add("freq", "dominant", fr[m][q.argmax(0)])
    for n, (a, b) in BANDS.items():
        add("freq", f"band{n}", q[(fr[m] >= a) & (fr[m] < b)].sum(0))
    e = np.stack([np.square(c).sum(0) for c in pywt.wavedec(x, "db4", level=5, axis=0)])
    e = e / (e.sum(0) + 1e-12)
    for k, v in zip(["a5", "d5", "d4", "d3", "d2"], e):
        add("wave", f"energy_{k}", v)
    add("wave", "entropy", -(e * np.log(e + 1e-12)).sum(0))

    pk = beats(x, fs)
    f["morph__n_beats"] = len(pk)
    rr = np.diff(pk) / fs
    f["morph__hr"] = 60 / np.median(rr) if len(rr) else np.nan
    f["morph__rr_sd"] = rr.std() if len(rr) > 1 else np.nan
    f["morph__rmssd"] = np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 2 else np.nan
    pre, post = int(0.25 * fs), int(0.45 * fs)
    pk = pk[(pk >= pre) & (pk + post < len(x))]
    if len(pk) >= 3:
        seg = np.stack([x[i - pre:i + post] for i in pk])
        b = np.median(seg, 0)
        b = b - b[int(.02 * fs):int(.06 * fs)].mean(0)
        # Agreement of single beats with the median beat = extraction quality.
        f["morph__quality"] = np.median([np.corrcoef(s.ravel(), b.ravel())[0, 1] for s in seg])
        slope = np.abs(np.gradient(b, axis=0)).sum(1)
        zone = slice(pre - int(.12 * fs), pre + int(.16 * fs))
        act = np.flatnonzero(slope[zone] > 0.15 * slope[zone].max())
        on, off = act[0] + zone.start, act[-1] + zone.start
        f["morph__qrs_width_ms"] = (off - on) * 1000 / fs   # slope-based estimate, not a clinical QRSd
        qrs = b[on:off + 1]
        area = qrs.sum(0) / fs
        f["morph__axis_sin"], f["morph__axis_cos"] = (
            lambda a: (np.sin(a), np.cos(a)))(np.arctan2(area[5] * 2 / np.sqrt(3), area[0]))
        add("morph", "r_amp", qrs.max(0))
        add("morph", "s_amp", qrs.min(0))
        late = qrs[len(qrs) // 2:]
        add("morph", "terminal", late.mean(0))              # e.g. late R' in V1 with right bundle branch block
        t = b[min(off + int(.06 * fs), len(b) - 5):]
        add("morph", "t_amp", np.where(t.max(0) > -t.min(0), t.max(0), t.min(0)))
    return f


def _job(args):
    cfg, ix, idx = args
    X = SignalStore(cfg, ix).get(idx)
    return idx, pd.DataFrame([extract(x.astype(np.float64), cfg.fs) for x in X]).astype(np.float32)


def build(cfg, ix):
    path = cfg.dir() / "features.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        if len(df) == len(ix) and (df["exam_id"].to_numpy() == ix["exam_id"].to_numpy()).all():
            return df.drop(columns="exam_id")
    small = ix[["file", "row"]]
    jobs = [(cfg, small, c) for c in np.array_split(np.arange(len(ix)), max(1, len(ix) // 1000))]
    with ProcessPoolExecutor(cfg.num_workers) as ex:
        parts = list(ex.map(_job, jobs))
    df = pd.concat([p for _, p in parts], ignore_index=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    df["demo__age"], df["demo__male"] = ix["age"].to_numpy(), ix["is_male"].to_numpy()
    df.assign(exam_id=ix["exam_id"].to_numpy()).to_parquet(path)
    pd.DataFrame(dict(feature=df.columns, group=[feature_group(c) for c in df.columns],
                      missing_frac=df.isna().mean().to_numpy())).to_csv(cfg.dir("audit") / "feature_dictionary.csv", index=False)
    log.info("features: %s", df.shape)
    return df
