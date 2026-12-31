"""Synthetic files with the CODE-15% / SaMi-Trop layout, for software tests ONLY.

Numbers obtained from this data say nothing about Chagas disease.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def _ecg(rng, n, rbbb, noise60):
    fs = 400
    t = np.arange(n) / fs
    rr = 60 / rng.uniform(55, 100)
    beats = np.arange(rng.uniform(0.1, 0.5), n / fs, rr) + 0
    x = np.zeros((n, 12), np.float32)
    amp = rng.uniform(0.7, 1.3) * np.linspace(-0.6, 1.4, 12)
    for b in beats:
        x += 0.12 * np.exp(-((t - b + 0.16) / 0.022) ** 2)[:, None]
        x += np.exp(-((t - b) / 0.012) ** 2)[:, None] * amp
        x += 0.25 * np.exp(-((t - b - 0.28) / 0.045) ** 2)[:, None] * np.sign(amp)
        if rbbb:
            x[:, 6:8] += 0.7 * np.exp(-((t - b - 0.05) / 0.016) ** 2)[:, None]
    x += 0.1 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6))[:, None]
    x += noise60 * np.sin(2 * np.pi * 60 * t)[:, None]
    return x + rng.normal(0, 0.02, x.shape)


def _pad(x):
    out = np.zeros((4096, 12), np.float32)
    s = (4096 - len(x)) // 2
    out[s:s + len(x)] = x
    return out


def make(root, n_per_part=300, parts=(0, 1), n_sami=60, prevalence=0.12, seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows, labels = [], []
    eid = 1000
    n_pat = int(n_per_part * len(parts) * 0.7)
    status = rng.random(n_pat) < prevalence
    for p in parts:
        tr, ids = [], []
        for _ in range(n_per_part):
            eid += 1
            pid = int(rng.integers(n_pat))
            pos = bool(status[pid])
            rb = rng.random() < (0.7 if pos else 0.08)
            tr.append(_pad(_ecg(rng, int(rng.choice([2934, 4096])), rb, 0.01)))
            ids.append(eid)
            rows.append(dict(exam_id=eid, age=int(rng.integers(20, 90)), is_male=bool(rng.random() < .4),
                             patient_id=pid, trace_file=f"exams_part{p}.hdf5", normal_ecg=not rb, RBBB=rb))
            labels.append(dict(exam_id=eid, patient_id=pid, chagas=pos))
        tr[3][:] = 0                      # empty recording: must be excluded and logged
        tr[5] = tr[4].copy()              # exact duplicate: must be excluded and logged
        with h5py.File(root / f"exams_part{p}.hdf5", "w") as f:
            f["tracings"] = np.stack(tr + [np.zeros((4096, 12), np.float32)])
            f["exam_id"] = np.array(ids + [0])   # trailing dummy id, not in exams.csv
    pd.DataFrame(rows).to_csv(root / "exams.csv", index=False)
    pd.DataFrame(labels).to_csv(root / "code15_chagas_labels.csv", index=False)
    s = root / "samitrop"
    s.mkdir(exist_ok=True)
    with h5py.File(s / "exams.hdf5", "w") as f:
        f["tracings"] = np.stack([_pad(_ecg(rng, int(rng.choice([2934, 4096])), rng.random() < .7, 0.03))
                                  for _ in range(n_sami)])
    pd.DataFrame(dict(exam_id=np.arange(n_sami) + 1, age=rng.integers(30, 90, n_sami),
                      is_male=rng.random(n_sami) < .4)).to_csv(s / "exams.csv", index=False)
    return root
