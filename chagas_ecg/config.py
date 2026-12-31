"""Every tunable setting lives here; override with Config(**changes)."""
import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _default_work():
    return "/kaggle/working/chagas" if Path("/kaggle/working").exists() else "work"


def _default_scratch():
    return "/kaggle/tmp/chagas" if Path("/kaggle/working").exists() else "work/scratch"


@dataclass
class Config:
    work_dir: str = field(default_factory=_default_work)
    scratch_dir: str = field(default_factory=_default_scratch)
    input_dirs: list = field(default_factory=lambda: ["/kaggle/input"])
    allow_download: bool = True
    parts: list = field(default_factory=lambda: list(range(18)))
    seed: int = 2025
    # Kaggle only keeps outputs of a notebook that ends normally, so stop early.
    time_budget_hours: float = 10.5

    # signals
    fs_raw: int = 400
    fs: int = 200           # Nyquist 100 Hz: keeps 60 Hz visible for the artefact study
    window_s: float = 5.0   # same for all records. 7 s would drop 5.3% of SaMi-Trop but 1.0% of CODE-15%
    gain: int = 1000        # same int16 scaling as the official preparation scripts
    max_flat_leads: int = 0

    # split (deterministic hash of patient id): test / validation / rest = training
    test_frac: float = 0.20
    val_frac: float = 0.10
    n_folds: int = 5

    # classical models
    tune_max_records: int = 60000
    n_estimators: int = 400

    # deep models
    epochs: int = 12
    patience: int = 4
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    neg_per_pos: int = 10   # negatives re-drawn every epoch
    width: int = 48
    num_workers: int = 4
    seeds: list = field(default_factory=lambda: [0, 1, 2])
    require_gpu: bool = field(default_factory=lambda: Path("/kaggle/working").exists())
    reliability_floor: float = 0.3

    # evaluation
    n_boot: int = 1000
    capacity: float = 0.05
    ig_records: int = 64
    robustness_max_records: int = 20000

    @property
    def work(self):
        return Path(self.work_dir)

    @property
    def scratch(self):
        return Path(self.scratch_dir)

    @property
    def n_samples(self):
        return int(round(self.window_s * self.fs))

    def dir(self, *names):
        p = self.work.joinpath(*names)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save(self):
        (self.dir() / "config.json").write_text(json.dumps(dataclasses.asdict(self), indent=2))


def is_kaggle():
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ
