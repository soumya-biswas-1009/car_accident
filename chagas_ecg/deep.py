"""1D networks, losses, training loop, prediction and Integrated Gradients (PyTorch)."""
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn
from sklearn.metrics import average_precision_score

from .classical import save_predictions
from .data import SignalStore

log = logging.getLogger("chagas")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- input pipeline (runs on the device)
def preprocess(x, fs, mode="filtered"):
    """x (B,T,12) -> (B,12,T). One scale per record keeps the ratios between leads."""
    x = x.transpose(1, 2)
    x = x - x.mean(-1, keepdim=True)
    if mode == "filtered":       # smooth 0.5-40 Hz zero-phase band-pass in the frequency domain
        f = torch.fft.rfftfreq(x.shape[-1], 1 / fs).to(x.device)
        gain = torch.sigmoid((f - 0.5) / 0.1) * torch.sigmoid((40 - f) / 1.5)
        x = torch.fft.irfft(torch.fft.rfft(x) * gain, n=x.shape[-1])
    return (x / (x.std((1, 2), keepdim=True) + 1e-6)).clamp(-15, 15)


def augment(x, fs):
    b, c, t = x.shape
    r = lambda *s: torch.rand(*s, device=x.device)  # noqa: E731
    x = x * (0.8 + 0.4 * r(b, 1, 1))
    x = x + torch.randn_like(x) * 0.1 * r(b, 1, 1)
    ph = 2 * np.pi * (torch.arange(t, device=x.device) / fs * (0.1 + 0.4 * r(b, 1, 1)) + r(b, c, 1))
    x = x + 0.2 * r(b, c, 1) * torch.sin(ph)
    return x * (r(b, c, 1) > 0.05)


# ---------------------------------------------------------------- networks
class CNN(nn.Module):
    def __init__(self, w):
        super().__init__()
        ch, layers = 12, []
        for c in (w, w * 2, w * 2, w * 4):
            layers += [nn.Conv1d(ch, c, 9, 2, 4), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2)]
            ch = c
        self.net, self.out = nn.Sequential(*layers), ch

    def forward(self, x):
        return self.net(x)


class Res(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(a, b, 15, stride, 7, bias=False), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(.2),
                               nn.Conv1d(b, b, 15, 1, 7, bias=False), nn.BatchNorm1d(b))
        self.s = nn.Sequential(nn.AvgPool1d(stride, stride, ceil_mode=True), nn.Conv1d(a, b, 1, bias=False), nn.BatchNorm1d(b))

    def forward(self, x):
        return fn.relu(self.f(x) + self.s(x))


class ResNet(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(12, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
                                 Res(w, w, 2), Res(w, 2 * w, 2), Res(2 * w, 3 * w, 2), Res(3 * w, 4 * w, 2))
        self.out = 4 * w

    def forward(self, x):
        return self.net(x)


class Inc(nn.Module):
    def __init__(self, a, w):
        super().__init__()
        self.b = nn.Conv1d(a, w, 1, bias=False)
        self.k = nn.ModuleList(nn.Conv1d(w, w, k, padding=k // 2, bias=False) for k in (9, 19, 39))
        self.p = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(a, w, 1, bias=False))
        self.n = nn.BatchNorm1d(4 * w)

    def forward(self, x):
        z = self.b(x)
        return fn.relu(self.n(torch.cat([k(z) for k in self.k] + [self.p(x)], 1)))


class InceptionTime(nn.Module):
    def __init__(self, w):
        super().__init__()
        w = max(4, w * 2 // 3)
        c = 4 * w
        self.stem = nn.Sequential(nn.Conv1d(12, w, 7, 2, 3, bias=False), nn.BatchNorm1d(w), nn.ReLU())
        self.a = nn.Sequential(Inc(w, w), Inc(c, w), Inc(c, w))
        self.sa = nn.Sequential(nn.Conv1d(w, c, 1, bias=False), nn.BatchNorm1d(c))
        self.b = nn.Sequential(Inc(c, w), Inc(c, w), Inc(c, w))
        self.out = c

    def forward(self, x):
        x = self.stem(x)
        x = fn.max_pool1d(fn.relu(self.a(x) + self.sa(x)), 2)
        return fn.relu(self.b(x) + x)


class Net(nn.Module):
    def __init__(self, arch, width, demo=False):
        super().__init__()
        self.body = dict(cnn=CNN, resnet=ResNet, inception=InceptionTime)[arch](width)
        self.demo = demo
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(self.body.out * 2 + 2 * demo, 1))

    def forward(self, x, d=None):
        z = self.body(x)
        z = torch.cat([z.mean(-1), z.amax(-1)] + ([d] if self.demo else []), 1)
        return self.head(z).squeeze(1)


# ---------------------------------------------------------------- losses
def loss_fn(kind, logit, y, w):
    bce = fn.binary_cross_entropy_with_logits(logit, y, reduction="none")
    if kind == "bce":
        return bce.mean()
    if kind == "weighted":       # proposed: per-label reliability weights
        return (w * bce).sum() / w.sum()
    p = torch.sigmoid(logit)
    pt = torch.where(y > .5, p, 1 - p).clamp(1e-6, 1)
    if kind == "focal":
        return ((1 - pt) ** 2 * bce).mean()
    if kind == "gce":            # generalised cross entropy, q = 0.7
        return ((1 - pt ** 0.7) / 0.7).mean()
    if kind == "bootstrap":      # soft bootstrapping, beta = 0.9
        return fn.binary_cross_entropy_with_logits(logit, 0.9 * y + 0.1 * p.detach())
    raise ValueError(kind)


# ---------------------------------------------------------------- experiment list
def experiments(cfg):
    """Stage 1 picks the architecture; {arch} in stage 2 is the stage-1 winner on validation PR-AUC."""
    s0 = cfg.seeds[:1]
    arch = {f"dl_{a}_bce": dict(arch=a, seeds=s0) for a in ("cnn", "resnet", "inception")}
    more = {
        "bce": dict(seeds=cfg.seeds),
        "reliability": dict(loss="weighted", seeds=cfg.seeds),
        # Control: same weights, randomly re-assigned inside each class. Must be worse than `reliability`.
        "reliability_shuffled": dict(loss="weighted", shuffle=True, seeds=cfg.seeds),
        "reliability_sami": dict(loss="weighted", sami=True, seeds=cfg.seeds),
        # Published idea (arXiv 2604.09782): target = share of positive labels over the patient's own ECGs.
        "patient_soft": dict(soft=True, seeds=cfg.seeds),
        "focal": dict(loss="focal", seeds=s0), "gce": dict(loss="gce", seeds=s0),
        "bootstrap": dict(loss="bootstrap", seeds=s0),
        "bce_minimal": dict(prep="minimal", seeds=s0), "bce_noaug": dict(aug=False, seeds=s0),
        "bce+demo": dict(demo=True, seeds=s0),
    }
    return arch, more


class Data:
    def __init__(self, cfg, ix):
        self.store = SignalStore(cfg, ix)
        self.demo = np.stack([np.nan_to_num(ix.age.to_numpy(np.float32) / 100, nan=.5), ix.is_male.to_numpy(np.float32)], 1)

    def batches(self, idx, bs, workers):
        """Ordered batches, a few read ahead in threads."""
        chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        with ThreadPoolExecutor(workers) as ex:
            q = []
            for i, c in enumerate(chunks):
                q.append((c, ex.submit(self.store.get, c)))
                if len(q) >= 2 * workers or i == len(chunks) - 1:
                    while q and (len(q) >= 2 * workers or i == len(chunks) - 1):
                        c0, f = q.pop(0)
                        yield (c0, torch.from_numpy(f.result()).to(DEVICE, non_blocking=True),
                               torch.from_numpy(self.demo[c0]).to(DEVICE))


@torch.no_grad()
def predict(net, data, idx, cfg, prep="filtered", corrupt=None):
    net.eval()
    out = []
    for _, x, d in data.batches(np.asarray(idx), cfg.batch_size * 2, cfg.num_workers):
        x = preprocess(corrupt(x) if corrupt else x, cfg.fs, prep)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            out.append(net(x, d).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_one(cfg, ix, data, W, arch, seed, loss="bce", prep="filtered", aug=True, demo=False, sami=False, shuffle=False, soft=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = ix.y.to_numpy(np.float32)
    split = ix.split.to_numpy()
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    target = y
    if soft:     # a patient is in one split only, so this never uses labels from another split
        target = ix.groupby("patient_id")["y"].transform("mean").to_numpy(np.float32)
    pos, neg = tr[target[tr] > 0], tr[target[tr] == 0]
    w = W.copy()
    if shuffle:
        w[pos], w[neg] = rng.permutation(w[pos]), rng.permutation(w[neg])
    n_neg = min(len(neg), cfg.neg_per_pos * len(pos))
    if sami:     # serology-confirmed positives have weight 1
        pos = np.r_[pos, np.flatnonzero(split == "sami_assist")]
    net = Net(arch, cfg.width, demo).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * -(-(len(pos) + n_neg) // cfg.batch_size)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps, pct_start=.2)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    best, state, wait, hist, t0 = -1, None, 0, [], time.time()
    for ep in range(cfg.epochs):
        net.train()
        order = rng.permutation(np.r_[pos, rng.choice(neg, n_neg, replace=False)])
        tot = 0.
        for c, x, d in data.batches(order, cfg.batch_size, cfg.num_workers):
            x = preprocess(x, cfg.fs, prep)
            if aug:
                x = augment(x, cfg.fs)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                z = net(x, d)
            l = loss_fn(loss, z.float(), torch.from_numpy(target[c]).to(DEVICE), torch.from_numpy(w[c]).to(DEVICE))
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += l.item() * len(c)
        ap = average_precision_score(y[va], predict(net, data, va, cfg, prep))
        hist.append(dict(epoch=ep, loss=tot / len(order), val_pr_auc=float(ap)))
        if ap > best:
            best, wait, state = ap, 0, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    net.load_state_dict(state)
    return net, float(best), hist, time.time() - t0


def load(cfg, run_id):
    ck = torch.load(cfg.dir("models") / f"{run_id}.pt", map_location="cpu", weights_only=True)
    net = Net(ck["arch"], ck["width"], ck["demo"]).to(DEVICE)
    net.load_state_dict(ck["state"])
    return net.eval(), ck["prep"]


def run(cfg, ix, deadline=None):
    if cfg.require_gpu and DEVICE.type == "cpu":
        log.warning("No GPU: deep models skipped. Turn the accelerator on and rerun.")
        return False
    data, W = Data(cfg, ix), np.load(cfg.dir() / "reliability.npy")
    arch_runs, more = experiments(cfg)

    def do(name, arch, seeds, **kw):
        final = cfg.dir("predictions") / f"{name}.json"
        if final.exists():
            return json.loads(final.read_text())["val_pr_auc"]
        ev = np.flatnonzero(ix.split != "train")
        if kw.get("sami"):
            ev = ev[ix.split.to_numpy()[ev] != "sami_assist"]
        raws, info = [], []
        for s in seeds:
            rid = f"{name}_s{s}"
            part = cfg.dir("models") / f"{rid}.npz"
            if not part.exists():
                if deadline and time.time() > deadline:
                    raise TimeoutError
                net, best, hist, sec = train_one(cfg, ix, data, W, arch, s, **kw)
                t = time.time()
                p = predict(net, data, ev, cfg, kw.get("prep", "filtered"))
                torch.save(dict(arch=arch, width=cfg.width, demo=kw.get("demo", False), prep=kw.get("prep", "filtered"),
                                state=net.state_dict()), cfg.dir("models") / f"{rid}.pt")
                np.savez(part, p=p, info=json.dumps(dict(
                    seed=s, val_pr_auc=best, train_s=sec, infer_ms_per_record=1e3 * (time.time() - t) / len(ev),
                    params=sum(q.numel() for q in net.parameters()), history=hist)))
                log.info("%s: validation PR-AUC %.4f, %.0f s", rid, best, sec)
            z = np.load(part)
            raws.append(z["p"])
            info.append(json.loads(str(z["info"])))
        raw = np.full(len(ix), np.nan)
        raw[ev] = np.mean(raws, 0)       # seeds are averaged on the logit scale
        v = float(np.mean([i["val_pr_auc"] for i in info]))
        save_predictions(cfg, ix, name, raw, dict(
            arch=arch, settings=kw, runs=info, val_pr_auc=v, train_s=sum(i["train_s"] for i in info),
            infer_ms_per_record=sum(i["infer_ms_per_record"] for i in info),
            size_mb=len(info) * info[0]["params"] * 4 / 1e6))
        return v

    try:
        v = {k["arch"]: do(n, **k) for n, k in arch_runs.items()}
        best = max(v, key=v.get)
        (cfg.dir() / "best_arch.json").write_text(json.dumps(dict(best=best, validation_pr_auc=v)))
        for tag, k in more.items():
            do(f"dl_main_{tag}", best, **k)
    except TimeoutError:
        log.warning("time budget reached; finished runs are saved, rerun to continue")
        return False
    return True


# ---------------------------------------------------------------- attribution
def integrated_gradients(net, x, d, steps=32):
    """x (B,12,T) preprocessed; zero baseline. Returns attributions and the relative completeness error."""
    net.eval()
    g = torch.zeros_like(x)
    for a in (torch.arange(steps, device=x.device) + .5) / steps:
        z = (x * a).requires_grad_(True)
        g += torch.autograd.grad(net(z, d).sum(), z)[0]
    att = (x * g / steps).detach()
    with torch.no_grad():
        gap = net(x, d) - net(torch.zeros_like(x), d)
    err = (att.sum((1, 2)) - gap).abs() / gap.abs().clamp_min(1e-3)
    return att.cpu().numpy(), err.cpu().numpy()
