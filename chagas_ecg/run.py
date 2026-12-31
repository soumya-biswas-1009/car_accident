"""Stage runner. Finished work is skipped, so an interrupted run can simply be started again."""
import argparse
import hashlib
import logging
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from . import analysis, classical, data, features
from .config import Config

log = logging.getLogger("chagas")
STATE = "chagas_state.txt"


def restore(cfg):
    """Continue from an earlier notebook version attached as input (signals are linked, the rest copied)."""
    if (cfg.work / STATE).exists():
        return
    found = sorted((p for d in cfg.input_dirs if Path(d).exists() for p in Path(d).rglob(STATE)),
                   key=lambda p: float(p.read_text().split()[0]), reverse=True)
    for state in found:          # newest first; older versions only fill the gaps
        old = state.parent
        log.info("continuing from %s", old)
        for p in old.rglob("*"):
            q = cfg.work / p.relative_to(old)
            if not p.is_file() or q.exists():     # is_file() is also False for dangling links
                continue
            q.parent.mkdir(parents=True, exist_ok=True)
            if p.parent.name == "signals":
                q.symlink_to(p)
            else:
                shutil.copy(p, q)


def archive_if_data_changed(cfg, ix):
    """Predictions are stored per record, so they are only valid for the exact same record list."""
    key = hashlib.sha256(ix[["source", "exam_id", "split"]].to_csv(index=False).encode()).hexdigest()
    f = cfg.dir() / "data_fingerprint.txt"
    if f.exists() and f.read_text() != key:
        old = cfg.dir(f"archive_{int(time.time())}")
        log.warning("the set of recordings changed: earlier results moved to %s", old)
        for n in ("features.parquet", "reliability.npy", "best_arch.json", "results.md", "predictions", "models", "tables"):
            if (cfg.work / n).exists():
                (cfg.work / n).rename(old / n)
    f.write_text(key)


def run(cfg):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout, force=True)
    t0 = time.time()
    end = t0 + cfg.time_budget_hours * 3600
    restore(cfg)
    cfg.save()
    log.addHandler(logging.FileHandler(cfg.dir() / "run.log"))
    (cfg.work / STATE).write_text(f"{time.time()}\n")
    if not data.prepare(cfg, end - 1800):
        return "INCOMPLETE: data conversion. Save this version, attach its output as input, run again."
    ix, allrec = data.build_index(cfg)
    archive_if_data_changed(cfg, ix)
    log.info("\n%s", "\n\n".join(t.to_string() for t in data.audit(cfg, ix, allrec)))
    F = features.build(cfg, ix)
    a = classical.run(cfg, ix, F, end - 2700)
    d = False
    if a:
        try:
            from . import deep
            d = deep.run(cfg, ix, end - 2700)
        except ImportError:
            log.warning("PyTorch is not installed: deep models skipped")
        analysis.run(cfg, ix, F)
    log.info("finished in %.1f min", (time.time() - t0) / 60)
    if not a:
        return "INCOMPLETE: classical models."
    return "COMPLETE" if d else "INCOMPLETE: deep models. Results so far are in results.md."


def quick(**kw):
    """Tiny settings for a software test."""
    d = dict(parts=[0, 1], n_estimators=30, tune_max_records=400, epochs=2, width=8, batch_size=32, seeds=[0], n_boot=30,
             require_gpu=False, allow_download=False, ig_records=4, num_workers=2)
    d.update(kw)
    return Config(**d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    ap.add_argument("--input", nargs="*", default=None, help="folders holding the raw files")
    ap.add_argument("--parts", type=int, nargs="*", default=None, help="CODE-15%% parts, 0-17")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="software test on generated data")
    a = ap.parse_args()
    if a.synthetic:
        from .synthetic import make
        w = Path(a.work or "work/synthetic")
        w.mkdir(parents=True, exist_ok=True)
        (w / "SYNTHETIC").touch()
        c = quick(work_dir=str(w), input_dirs=[str(make(w / "raw"))])
    else:
        kw = {k: v for k, v in dict(work_dir=a.work, input_dirs=a.input, parts=a.parts).items() if v is not None}
        c = Config(allow_download=not a.no_download, **kw)
    print(run(c))
