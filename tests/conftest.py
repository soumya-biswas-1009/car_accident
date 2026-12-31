import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))


@pytest.fixture(scope="session")
def prepared(tmp_path_factory):
    from chagas_ecg import data
    from chagas_ecg.run import quick
    from chagas_ecg.synthetic import make
    d = tmp_path_factory.mktemp("d")
    cfg = quick(work_dir=str(d / "w"), scratch_dir=str(d / "s"), input_dirs=[str(make(d / "raw", n_per_part=150, n_sami=30))])
    assert data.prepare(cfg)
    ix, allrec = data.build_index(cfg)
    return cfg, ix, allrec
