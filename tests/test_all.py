import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score

from chagas_ecg import classical, data, deep, features
from chagas_ecg import metrics as M
from chagas_ecg import run as R
from chagas_ecg.config import Config


def brute_capacity(y, s, frac, n=4000):
    """Same procedure as the official Challenge scorer: random tie breaking, averaged."""
    r, cap, out = np.random.default_rng(0), int(frac * len(y)), []
    for _ in range(n):
        i = r.permutation(len(y))
        out.append(y[i][np.argsort(s[i], kind="stable")[::-1][:cap]].sum())
    return np.mean(out) / y.sum()


@pytest.mark.parametrize("decimals", [0, 1, 8])
def test_tpr_at_capacity_matches_official_procedure(decimals):
    r = np.random.default_rng(1)
    y = (r.random(400) < .1).astype(int)
    s = np.round(r.normal(size=400) + y, decimals)
    assert M.tpr_at_capacity(y, s, .05) == pytest.approx(brute_capacity(y, s, .05), abs=.01)


def test_weighted_capacity_equals_replication():
    r = np.random.default_rng(2)
    y, s, w = (r.random(300) < .2).astype(int), np.round(r.normal(size=300), 1), r.integers(0, 4, 300)
    assert M.tpr_at_capacity(y, s, .1, w) == pytest.approx(M.tpr_at_capacity(np.repeat(y, w), np.repeat(s, w), .1))


def test_calibration_keeps_ranking_and_holm():
    r = np.random.default_rng(3)
    y = (r.random(2000) < .1).astype(int)
    s = r.normal(size=2000) + y
    p = M.fit_platt(y, s)(s)
    assert average_precision_score(y, p) == pytest.approx(average_precision_score(y, s))
    assert abs(p.mean() - y.mean()) < .01
    assert np.allclose(M.holm([.01, .04, .03]), [.03, .06, .06])


def test_exclusions_are_logged(prepared):
    _, ix, allrec = prepared
    n = allrec.reason.value_counts()
    assert (n["empty"], n["duplicate_signal"], n["no_label_or_metadata"]) == (2, 2, 2)
    assert len(ix) == n[""] and not ix.hash.duplicated().any()


def test_no_patient_leakage_and_stable_split(prepared):
    cfg, ix, _ = prepared
    c = ix[ix.source == "code15"]
    assert c.groupby("patient_id").split.nunique().max() == 1
    assert c.groupby("patient_id").fold.nunique().max() == 1
    assert not set(ix[ix.split == "sami_eval"].patient_id) & set(ix[ix.split == "sami_assist"].patient_id)
    ids = pd.Series([f"C{i}" for i in range(20000)])
    a, _ = data.assign_split(ids, cfg)
    b, _ = data.assign_split(ids[::-1], cfg)
    assert (a == b[::-1]).all()
    assert abs((a == "test").mean() - .2) < .01 and abs((a == "val").mean() - .1) < .01


def test_signal_store_keeps_order_and_scale(prepared):
    cfg, ix, _ = prepared
    i = np.random.default_rng(0).permutation(len(ix))[:40]
    X = data.SignalStore(cfg, ix).get(i)
    for x, (_, r) in zip(X, ix.iloc[i].iterrows()):
        ref = np.load(cfg.dir("signals") / f"{r.file}.npy", mmap_mode="r")[r.row]
        assert np.allclose(x, ref / cfg.gain)


def test_padding_length_is_not_visible():
    """The stored window must not depend on how much zero padding surrounds the signal."""
    cfg = Config(work_dir="unused")
    x = np.random.default_rng(0).normal(size=(2934, 12))
    a, _ = data.convert_one(np.r_[np.zeros((581, 12)), x, np.zeros((581, 12))], cfg)
    b, _ = data.convert_one(x, cfg)
    assert a.shape == (cfg.n_samples, 12) and (a == b).all()
    assert data.convert_one(x[:1000], cfg)[1]["reason"] == "too_short"


def test_features_heart_rate():
    fs, t = 200, np.arange(1400) / 200
    x = sum(np.exp(-((t - b) / .012) ** 2) for b in np.arange(.4, 7, .8))[:, None] * np.linspace(.5, 1.5, 12)
    f = features.extract(x + np.random.default_rng(0).normal(0, .01, x.shape), fs)
    assert f["morph__hr"] == pytest.approx(75, abs=2) and f["morph__quality"] > .95


def test_reliability_weights_are_training_only(prepared):
    cfg, ix, _ = prepared
    X = np.random.default_rng(0).normal(size=(len(ix), 5)).astype(np.float32)
    X[:, 0] += ix.y
    (cfg.dir() / "reliability.npy").unlink(missing_ok=True)
    make, grid = classical.zoo(cfg, 5)["lightgbm"]
    w = classical.reliability(cfg, ix, X, make, grid[0])
    tr = (ix.split == "train").to_numpy()
    assert (w[~tr] == 1).all() and w[tr].min() >= cfg.reliability_floor - 1e-6 and w[tr].std() > 0


@pytest.mark.parametrize("arch", ["cnn", "resnet", "inception"])
def test_network_shapes_and_gradient(arch):
    net = deep.Net(arch, 8, True)
    z = net(torch.randn(3, 12, 1400), torch.rand(3, 2))
    for k in ("bce", "weighted", "focal", "gce", "bootstrap"):
        deep.loss_fn(k, z, torch.tensor([1., 0., 1.]), torch.ones(3)).backward(retain_graph=True)
    assert z.shape == (3,) and all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_filter_removes_mains_and_wander():
    t = torch.arange(1400) / 200
    s = torch.sin(2 * np.pi * 10 * t)
    x = (s + 2 * torch.sin(2 * np.pi * 60 * t) + 2 * torch.sin(2 * np.pi * .1428571 * t))[None, :, None].repeat(1, 1, 12)
    y = deep.preprocess(x, 200)
    assert torch.corrcoef(torch.stack([y[0, 0], s]))[0, 1] > .99


def test_integrated_gradients_completeness():
    torch.manual_seed(0)
    _, e = deep.integrated_gradients(deep.Net("cnn", 8).eval(), torch.randn(2, 12, 1400), None, 128)
    assert e.max() < .1


def test_restore_and_archive(tmp_path, prepared):
    _, ix, _ = prepared
    old = tmp_path / "in" / "v1"
    (old / "signals").mkdir(parents=True)
    (old / "signals" / "a.npy").write_text("x")
    (old / "predictions").mkdir()
    (old / "predictions" / "m.json").write_text("{}")
    (old / R.STATE).write_text("1.0\n")
    cfg = R.quick(work_dir=str(tmp_path / "w"), input_dirs=[str(tmp_path / "in")])
    R.restore(cfg)
    assert (cfg.work / "signals" / "a.npy").is_symlink() and (cfg.work / "predictions" / "m.json").exists()
    R.archive_if_data_changed(cfg, ix)
    R.archive_if_data_changed(cfg, ix)
    assert (cfg.work / "predictions").exists()
    R.archive_if_data_changed(cfg, ix.iloc[1:])
    assert not (cfg.work / "predictions").exists() and list(cfg.work.glob("archive_*/predictions/m.json"))


def test_fast_bootstrap_equals_sklearn():
    from sklearn.metrics import roc_auc_score
    r = np.random.default_rng(4)
    y = (r.random(500) < .15).astype(int)
    p = np.round(r.normal(size=500) + y, 1)
    b = M.PatientBootstrap(y, r.integers(0, 200, 500), 20)
    assert np.allclose(b.draws(p, "roc_auc"), [roc_auc_score(y, p, sample_weight=w) for w in b.w])
    assert np.allclose(b.draws(p, "pr_auc"), [average_precision_score(y, p, sample_weight=w) for w in b.w])


def test_segmented_download_resumes(tmp_path):
    import hashlib
    import http.server
    import threading
    blob, asked = np.random.default_rng(0).bytes(1000), []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            a, b = map(int, self.headers["Range"][6:].split("-"))
            asked.append(a)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/1000")
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            self.wfile.write(blob[a:b + 1])

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    (tmp_path / "f.partial").write_bytes(blob[:300] + bytes(700))
    (tmp_path / "f.segments").write_text("0\n")
    f = data._fetch(f"http://127.0.0.1:{srv.server_port}/f", tmp_path / "f", hashlib.md5(blob).hexdigest(), seg=300)
    srv.shutdown()
    assert f.read_bytes() == blob and sorted(asked) == [0, 300, 600, 900]   # 0 = size probe only
    assert not list(tmp_path.glob("f.*"))
