"""Locate/download raw files, convert to compact int16 arrays, audit, split."""
import hashlib
import json
import logging
import shutil
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import resample_poly, welch

log = logging.getLogger("chagas")
ZENODO = {"code15": "4916206", "samitrop": "4905618"}
LABEL_URLS = ["https://moody-challenge.physionet.org/2025/data/code15_chagas_labels.zip",
              "https://physionetchallenges.org/2025/data/code15_chagas_labels.zip"]


# ---------------------------------------------------------------- acquisition
def _open(url, first=None, last=None):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    if first is not None:
        req.add_header("Range", f"bytes={first}-{last}")
    return urllib.request.urlopen(req, timeout=60)


def _retry(job, what, tries):
    for k in range(tries):
        try:
            return job()
        except Exception as e:  # noqa: BLE001 - retried, then re-raised
            if k == tries - 1:
                raise
            wait = min(60, 5 * 2 ** k)
            if isinstance(e, urllib.error.HTTPError) and (e.headers.get("Retry-After") or "").isdigit():
                wait = min(300, int(e.headers["Retry-After"]) + 1)
            log.warning("%s: %s; retry in %d s", what, e, wait)
            time.sleep(wait)


def _fetch(url, dest, md5=None, tries=8, connections=3, seg=64 << 20):
    """Segmented, resumable download. Zenodo refuses more than about three connections at once."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp, done = dest.with_name(dest.name + ".partial"), dest.with_name(dest.name + ".segments")

    def probe():
        with _open(url, 0, 0) as r:
            return int(r.headers["Content-Range"].split("/")[-1]) if r.status == 206 else None

    size = _retry(probe, dest.name, tries)
    if size is None:            # server without range support
        def whole():
            with _open(url) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
                if f.tell() < int(r.headers.get("Content-Length") or 0):
                    raise IOError("connection closed early")
        _retry(whole, dest.name, tries)
    else:
        have = set(done.read_text().split()) if done.exists() and tmp.exists() else set()
        if not have:
            with open(tmp, "wb") as f:
                f.truncate(size)
            done.write_text("")
        lock = threading.Lock()

        def part(a):
            b = min(a + seg, size) - 1

            def job():
                with _open(url, a, b) as r, open(tmp, "r+b") as f:
                    if r.status != 206:
                        raise IOError("range request ignored")
                    f.seek(a)
                    shutil.copyfileobj(r, f, 1 << 20)
                    if f.tell() != b + 1:
                        raise IOError("segment incomplete")
            _retry(job, f"{dest.name} @{a >> 20} MB", tries)
            with lock, open(done, "a") as f:
                f.write(f"{a}\n")

        t = time.time()
        with ThreadPoolExecutor(connections) as ex:
            list(ex.map(part, [a for a in range(0, size, seg) if str(a) not in have]))
        log.info("%s: %.2f GB in %.0f s", dest.name, size / 1e9, time.time() - t)
    if md5:
        h = hashlib.md5()
        with open(tmp, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        if h.hexdigest() != md5:
            tmp.unlink(), done.unlink(missing_ok=True)
            raise IOError(f"MD5 mismatch for {dest.name}; run again")
    tmp.replace(dest)
    done.unlink(missing_ok=True)
    return dest


def _zenodo_files(record):
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as r:
        files = json.load(r)["files"]
    return {f["key"]: (f["links"]["self"], f["checksum"].split(":")[-1]) for f in files}


class Source:
    """Finds a raw file in the attached inputs, otherwise downloads it."""

    def __init__(self, cfg):
        self.cfg, self._index = cfg, {}
        self.raw = cfg.scratch / "raw"
        self.files = [p for d in cfg.input_dirs if Path(d).exists() for p in Path(d).rglob("*") if p.is_file()]

    def _zen(self, ds):
        if ds not in self._index:
            self._index[ds] = _zenodo_files(ZENODO[ds])
        return self._index[ds]

    def local(self, name, sami):
        # both datasets contain an "exams.csv", so tell them apart by folder or by columns
        hits = [p for p in self.files if p.name == name]
        if name == "exams.csv":
            hits = [p for p in hits if ("patient_id" not in pd.read_csv(p, nrows=1).columns) == sami]
        return hits[0] if hits else None

    def _extract(self, z, member, dest):
        with zipfile.ZipFile(z) as f:
            name = next(n for n in f.namelist() if Path(n).name == member)
            with f.open(name) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 22)
        z.unlink()
        return dest

    def get(self, name, ds):
        """Returns (path, is_temporary)."""
        p = self.local(name, ds == "samitrop")
        if p:
            return p, False
        dest = self.raw / ds / name
        if dest.exists():
            return dest, True
        if not self.cfg.allow_download:
            raise FileNotFoundError(f"{name} ({ds}) not in {self.cfg.input_dirs} and downloads are off")
        if name == "code15_chagas_labels.csv":
            err = None
            for u in LABEL_URLS:
                try:
                    return self._extract(_fetch(u, dest.with_suffix(".zip"), tries=3), name, dest), True
                except Exception as e:  # noqa: BLE001
                    err = e
            raise RuntimeError("Could not download the Challenge labels; attach them as a dataset") from err
        remote = self._zen(ds)
        if name in remote:
            return _fetch(remote[name][0], dest, remote[name][1]), True
        zname = Path(name).with_suffix(".zip").name
        url, md5 = remote[zname]
        return self._extract(_fetch(url, dest.with_suffix(".zip"), md5), name, dest), True


# ---------------------------------------------------------------- conversion
def _signature(x, fs):
    """Acquisition descriptors. Used to probe source confounding, never as model inputs."""
    f, p = welch(x, fs, nperseg=fs * 2, axis=0)
    p = p.mean(1) + 1e-12
    tot = p[(f >= 0.5) & (f < 150)].sum()
    band = lambda a, b: float(np.log10(p[(f >= a) & (f < b)].sum() / tot + 1e-9))  # noqa: E731
    return dict(sig_50hz=band(48, 52), sig_60hz=band(58, 62), sig_lf=band(0, 0.5),
                sig_hf=band(100, 199), sig_std=float(x.std()),
                sig_step=float(np.min(np.diff(np.unique(np.round(x[:, 1], 6)))[:50], initial=1.0)))


def convert_one(raw, cfg):
    """raw (T,12) in the published units -> (int16 window, info). Window is None if excluded."""
    nz = np.flatnonzero(np.any(raw != 0, axis=1))
    if not len(nz):
        return None, dict(reason="empty", n_valid=0)
    x = raw[nz[0]:nz[-1] + 1].astype(np.float64)
    info = dict(reason="", n_valid=len(x), n_nonfinite=int((~np.isfinite(x)).sum()))
    x = np.nan_to_num(x, nan=0., posinf=0., neginf=0.)
    w = int(cfg.window_s * cfg.fs_raw)
    if len(x) < w:
        info["reason"] = "too_short"
        return None, info
    s = (len(x) - w) // 2
    x = x[s:s + w]
    info["n_flat"] = int((x.std(0) < 1e-6).sum())
    if info["n_flat"] > cfg.max_flat_leads:
        info["reason"] = "flat_lead"
        return None, info
    info.update(_signature(x, cfg.fs_raw))
    y = resample_poly(x, cfg.fs, cfg.fs_raw, axis=0, padtype="line")
    d = np.round(y * cfg.gain)
    info["clipped"] = float((np.abs(d) > 32767).mean())
    d = np.clip(d, -32767, 32767).astype(np.int16)
    info["hash"] = hashlib.blake2b(d.tobytes(), digest_size=12).hexdigest()
    return d, info


def _convert_file(h5, meta, exam_ids, name, cfg):
    out = cfg.dir("signals")
    n = len(exam_ids)
    tmp = out / f"{name}.tmp.npy"
    arr = np.lib.format.open_memmap(tmp, "w+", np.int16, (n, cfg.n_samples, 12))
    rows, k = [], 0
    with h5py.File(h5, "r") as f:
        tr = f["tracings"]
        for a in range(0, n, 256):
            block = tr[a:min(a + 256, n)]
            for j, raw in enumerate(block):
                eid = int(exam_ids[a + j])
                if eid not in meta.index:
                    rows.append(dict(exam_id=eid, reason="no_label_or_metadata", row=-1))
                    continue
                d, info = convert_one(raw, cfg)
                info.update(exam_id=eid, row=-1)
                if d is not None:
                    arr[k], info["row"] = d, k
                    k += 1
                rows.append(info)
    arr.flush()
    del arr
    # truncate to the used rows without loading everything in memory
    src = np.load(tmp, mmap_mode="r")
    dst = np.lib.format.open_memmap(out / f"{name}.npy", "w+", np.int16, (k, cfg.n_samples, 12))
    for a in range(0, k, 4096):
        dst[a:a + 4096] = src[a:min(a + 4096, k)]
    dst.flush()
    del src, dst
    tmp.unlink()
    df = pd.DataFrame(rows).merge(meta.reset_index(), on="exam_id", how="left")
    df["file"] = name
    df.to_parquet(out / f"{name}.parquet")   # written last: marks the part as finished
    log.info("%s: %d recordings read, %d kept", name, n, k)


def _bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "t", "yes"])


def prepare(cfg, deadline=None):
    """Convert all configured parts. Returns False when time ran out first (rerun to continue)."""
    src, out = Source(cfg), cfg.dir("signals")
    if not (out / "samitrop.parquet").exists():
        csv, _ = src.get("exams.csv", "samitrop")
        meta = pd.read_csv(csv)
        meta["exam_id"] = meta["exam_id"].astype(int)
        h5, tmp = src.get("exams.hdf5", "samitrop")
        with h5py.File(h5, "r") as f:
            if len(f["tracings"]) != len(meta):
                raise ValueError("SaMi-Trop: exams.csv and exams.hdf5 have different lengths")
        ids = meta["exam_id"].to_numpy()
        m = meta[["exam_id", "age", "is_male"]].copy()
        m["is_male"], m["chagas"], m["source"] = _bool(m["is_male"]), True, "samitrop"
        # No patient id is published here: each exam is treated as its own patient.
        m["patient_id"] = [f"S{i}" for i in m["exam_id"]]
        _convert_file(h5, m.set_index("exam_id"), ids, "samitrop", cfg)
        if tmp:
            Path(h5).unlink()
    meta = None
    for p in cfg.parts:
        name = f"code15_{p:02d}"
        if (out / f"{name}.parquet").exists():
            continue
        if deadline and time.time() > deadline:
            log.warning("time budget reached before %s", name)
            return False
        if meta is None:
            exams = pd.read_csv(src.get("exams.csv", "code15")[0])
            lab = pd.read_csv(src.get("code15_chagas_labels.csv", "code15")[0])
            meta = exams[["exam_id", "patient_id", "age", "is_male"]].merge(
                lab[["exam_id", "chagas"]], on="exam_id", how="inner", validate="one_to_one")
            meta["is_male"], meta["chagas"] = _bool(meta["is_male"]), _bool(meta["chagas"])
            meta["patient_id"], meta["source"] = "C" + meta["patient_id"].astype(str), "code15"
            meta = meta.set_index("exam_id")
        h5, tmp = src.get(f"exams_part{p}.hdf5", "code15")
        with h5py.File(h5, "r") as f:
            ids = f["exam_id"][:]
        _convert_file(h5, meta, ids, name, cfg)
        if tmp:
            Path(h5).unlink()
    return True


# ---------------------------------------------------------------- index, split, access
def _unit_hash(key, salt):
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def assign_split(patient_ids, cfg):
    """Depends only on the patient id, so one patient can never be in two splits."""
    u = np.array([_unit_hash(p, f"split{cfg.seed}") for p in patient_ids])
    split = np.where(u < cfg.test_frac, "test", np.where(u < cfg.test_frac + cfg.val_frac, "val", "train"))
    fold = np.array([int(_unit_hash(p, f"fold{cfg.seed}") * cfg.n_folds) for p in patient_ids])
    return split, fold


def build_index(cfg):
    names = ["samitrop"] + [f"code15_{p:02d}" for p in cfg.parts]
    allrec = pd.concat([pd.read_parquet(cfg.dir("signals") / f"{n}.parquet") for n in names], ignore_index=True)
    allrec["reason"] = allrec["reason"].fillna("")
    ok = allrec["reason"] == ""
    # Exact duplicates would leak across splits when they carry different patient ids.
    dup = ok & allrec.where(ok)["hash"].duplicated(keep="first")
    allrec.loc[dup, "reason"] = "duplicate_signal"
    ix = allrec[allrec["reason"] == ""].reset_index(drop=True)
    ix["y"] = ix["chagas"].astype(bool).astype(int)
    ix["is_male"] = ix["is_male"].astype(bool).astype(np.float32)
    ix["age"] = pd.to_numeric(ix["age"], errors="coerce").astype(np.float32)
    split, fold = assign_split(ix["patient_id"], cfg)
    # SaMi-Trop: a hash-chosen half may assist training (Experiment C only); the rest is never trained on.
    s = ix["source"] == "samitrop"
    half = np.array([_unit_hash(p, f"sami{cfg.seed}") < 0.5 for p in ix["patient_id"]])
    ix["split"] = np.where(s, np.where(half, "sami_assist", "sami_eval"), split)
    ix["fold"] = np.where(s, -1, fold)
    ix.to_parquet(cfg.dir() / "index.parquet")
    allrec.to_parquet(cfg.dir() / "all_records.parquet")
    c = ix[ix.source == "code15"]
    assert c.groupby("patient_id")["split"].nunique().max() == 1, "patient leakage"
    return ix, allrec


class SignalStore:
    def __init__(self, cfg, ix):
        self.maps = {n: np.load(cfg.dir("signals") / f"{n}.npy", mmap_mode="r") for n in ix["file"].unique()}
        self.names = list(self.maps)
        self.f = ix["file"].map({n: i for i, n in enumerate(self.names)}).to_numpy()
        self.r = ix["row"].to_numpy().astype(int)
        self.gain, self.shape = cfg.gain, (cfg.n_samples, 12)

    def get(self, idx):
        """(n, T, 12) float32 in published units."""
        idx = np.asarray(idx)
        out = np.empty((len(idx),) + self.shape, np.float32)
        for k in np.unique(self.f[idx]):
            m = np.flatnonzero(self.f[idx] == k)
            m = m[np.argsort(self.r[idx[m]])]
            out[m] = self.maps[self.names[k]][self.r[idx[m]]]
        out /= self.gain
        return out


# ---------------------------------------------------------------- audit
PUBLISHED = {"code15": dict(recordings=345779, patients=233770), "samitrop": dict(recordings=1631, patients=None)}


def audit(cfg, ix, allrec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, fig = cfg.dir("audit"), cfg.dir("figures")
    rows = []
    for s, g in allrec.dropna(subset=["source"]).groupby("source"):
        k = ix[ix.source == s]
        pat = k.groupby("patient_id")["y"]
        rows.append(dict(source=s, published_recordings=PUBLISHED[s]["recordings"],
                         published_patients=PUBLISHED[s]["patients"], recordings_read=len(g),
                         recordings_usable=len(k), patients=k.patient_id.nunique(), positives=int(k.y.sum()),
                         prevalence=k.y.mean(), duplicate_exam_ids=int(g.exam_id.duplicated().sum()),
                         patients_with_conflicting_labels=int((pat.nunique() > 1).sum()),
                         missing_age=int(k.age.isna().sum()), age_mean=k.age.mean(), male_frac=k.is_male.mean(),
                         clipped_records=int((k.clipped > 0).sum()),
                         nonfinite_records=int((k.n_nonfinite > 0).sum())))
    stats = pd.DataFrame(rows)
    stats.to_csv(d / "dataset_statistics.csv", index=False)
    allrec["dataset"] = np.where(allrec.file == "samitrop", "samitrop", "code15")
    exc = allrec[allrec.reason != ""].groupby(["dataset", "reason"]).size().rename("n").reset_index()
    exc.to_csv(d / "exclusions.csv", index=False)
    sp = ix.groupby(["source", "split"]).agg(recordings=("y", "size"), patients=("patient_id", "nunique"),
                                             positives=("y", "sum")).reset_index()
    sp.to_csv(d / "split_summary.csv", index=False)
    ix.groupby(["source", "patient_id"]).size().groupby("source").value_counts().rename("patients") \
        .rename_axis(["source", "recordings_per_patient"]).reset_index().to_csv(d / "patient_distribution.csv", index=False)
    f, ax = plt.subplots(1, 3, figsize=(15, 4))
    ix[ix.source == "code15"].y.value_counts().sort_index().plot.bar(ax=ax[0], title="CODE-15% self-reported label")
    ax[0].set_yscale("log")
    for s, g in allrec[allrec.reason == ""].groupby("source"):
        ax[1].hist(g.n_valid / cfg.fs_raw, 40, density=True, alpha=.6, label=s)
        ax[2].hist(g.sig_60hz, 60, density=True, alpha=.6, label=s)
    ax[1].set(title="Length without zero padding", xlabel="s")
    ax[2].set(title="Relative 60 Hz power", xlabel="log10")
    ax[1].legend(), ax[2].legend()
    f.tight_layout(), f.savefig(fig / "audit.png", dpi=150), plt.close(f)
    (d / "dataset_audit.md").write_text(
        "# Dataset audit\n\nGenerated from the processed files; parts used: "
        f"{cfg.parts}. CODE-15% labels are self-reported. The sampling rate ({cfg.fs_raw} Hz) and lead order are "
        "taken from the dataset documentation; the files do not store them. SaMi-Trop publishes no patient id, so "
        "each exam is treated as one patient.\n\n## Statistics\n```\n" + stats.T.to_string() +
        "\n```\n\n## Exclusions\n```\n" + (exc.to_string(index=False) if len(exc) else "none") +
        "\n```\n\n## Splits\n```\n" + sp.to_string(index=False) + "\n```\n")
    return stats, exc, sp
