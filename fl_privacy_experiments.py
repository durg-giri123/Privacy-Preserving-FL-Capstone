#!/usr/bin/env python3
"""
fl_privacy_experiments.py

Runs the experiments behind Tables 4 and 5 of the paper "Privacy Preservation
Using Federated Learning" (CIFAR-10 only) and builds the tables from the logs.

WHAT IT IMPLEMENTS
  Methods   : centralized, fedavg (also scored as "fedavg + fine-tuning"),
              fedprox, fedper, qsgd, topk (top-k + leftovers), proposed,
              proposed_rdp (record-level DP), proposed_cdp (client-level DP),
              proposed_cdp_dense (client-level DP, noise on every entry, for H3)
  Ablations : abl_nohead, abl_uniform, abl_noleftovers, abl_noexplore,
              abl_fulldownload
  Data      : CIFAR-10, 100 clients, Dirichlet label skew, a local test set per
              client with the same class mix as that client's training data.
  Cost      : every byte sent up and down is counted. Round time is simulated
              from 1 / 5 / 20 Mbps uplinks (downlink = 2x uplink). Training time
              is ignored, as in the paper.

IMPORTANT NOTES
  * This is a plain PyTorch simulation, not a Flower simulation. The paper text
    says "Flower"; either change that sentence or port the two functions
    local_update() and server_round() to a Flower client and strategy.
  * Default hyperparameters are starting values. Tune lr / clip on a validation
    split before reporting. Nothing here is tuned.
  * Client-level DP with only 100 clients and 10 per round needs large noise to
    give a small epsilon, so accuracy will drop sharply. Report whatever epsilon
    and accuracy you actually get.
  * Record-level DP uses Poisson sampling of examples and per-example clipping
    on body AND head together (see paper, Section on privacy). Epsilon comes
    from Opacus' RDP analysis; the largest epsilon over clients is reported.
  * "Same accuracy" target = 90% of FedAvg's final accuracy (mean of its last 3
    evaluations) on the same seed. It is checked every --eval_every rounds.

USAGE (Colab, GPU runtime)
  !pip install torch torchvision opacus numpy
  # quick check that everything runs (about a minute on CPU):
  !python fl_privacy_experiments.py --synthetic --clients 20 --m 4 --rounds 6 \
        --eval_every 2 --seeds 0 --cent_epochs 2 --out results_smoke
  # real run, one skew level, three seeds:
  !python fl_privacy_experiments.py --alpha 0.1 --seeds 0 1 2 --out results
  # build the tables:
  !python fl_privacy_experiments.py --summarize results
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DELTA = 1e-5
TIER_FRACS = (0.05, 0.05, 0.10)   # tier 1, 2, 3 slots -> cumulative 5%, 10%, 20%
TIER_MBPS = (1.0, 5.0, 20.0)      # uplink speed of tier 1, 2, 3

TABLE4_ORDER = ["centralized", "fedavg", "fedavg_ft", "fedprox", "fedper", "topk",
                "qsgd", "proposed", "proposed_rdp", "proposed_cdp", "proposed_cdp_dense"]
TABLE5_ORDER = ["proposed", "abl_nohead", "abl_uniform", "abl_noleftovers",
                "abl_noexplore", "abl_fulldownload"]
NAMES = {
    "centralized": "Centralized", "fedavg": "FedAvg", "fedavg_ft": "FedAvg + fine-tuning",
    "fedprox": "FedProx", "fedper": "FedPer", "topk": "Top-$k$ + leftovers",
    "qsgd": "QSGD-style quantization", "proposed": "Proposed, no DP",
    "proposed_rdp": "Proposed, record-level DP", "proposed_cdp": "Proposed, client-level DP",
    "proposed_cdp_dense": "Client-level DP, noise on all entries",
    "abl_nohead": "No personal head", "abl_uniform": "Same upload size for all",
    "abl_noleftovers": "No leftovers", "abl_noexplore": "No random entries",
    "abl_fulldownload": "Full 32-bit download",
}

DEFAULT_SPEC = dict(scope="body", personal=True, comp="prop", prox=0.0, dp=None,
                    noise_all=False, uniform=False, leftovers=True, explore=0.10,
                    dense_down=False)
SPECS = {
    "fedavg": dict(scope="all", personal=False, comp="none"),
    "fedprox": dict(scope="all", personal=False, comp="none", prox=0.01),
    "fedper": dict(comp="none"),
    "qsgd": dict(scope="all", personal=False, comp="qsgd"),
    "topk": dict(scope="all", personal=False, comp="topk"),
    "proposed": dict(),
    "proposed_rdp": dict(dp="record"),
    "proposed_cdp": dict(dp="client"),
    "proposed_cdp_dense": dict(dp="client", noise_all=True),
    "abl_nohead": dict(scope="all", personal=False),
    "abl_uniform": dict(uniform=True),
    "abl_noleftovers": dict(leftovers=False),
    "abl_noexplore": dict(explore=0.0),
    "abl_fulldownload": dict(dense_down=True),
}
GROUPS = {
    "table4": ["centralized", "fedavg", "fedprox", "fedper", "topk", "qsgd",
               "proposed", "proposed_rdp", "proposed_cdp"],
    "ablation": ["abl_nohead", "abl_uniform", "abl_noleftovers", "abl_noexplore",
                 "abl_fulldownload"],
}
GROUPS["all"] = GROUPS["table4"] + ["proposed_cdp_dense"] + GROUPS["ablation"]


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_data(root, synthetic):
    """Returns float32 CPU tensors: xtr, ytr, xte, yte."""
    if synthetic:  # tiny learnable fake data, only for checking that code runs
        g = np.random.default_rng(1234)
        protos = g.normal(0, 1, (10, 3, 32, 32)).astype(np.float32)

        def make(n):
            y = np.repeat(np.arange(10), n)
            x = protos[y] + 1.5 * g.normal(0, 1, (len(y), 3, 32, 32)).astype(np.float32)
            return x, y
        xtr, ytr = make(1000)
        xte, yte = make(200)
    else:
        from torchvision import datasets
        tr = datasets.CIFAR10(root, train=True, download=True)
        te = datasets.CIFAR10(root, train=False, download=True)
        mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)

        def conv(ds):
            x = ds.data.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
            return (x - mean) / std, np.array(ds.targets)
        xtr, ytr = conv(tr)
        xte, yte = conv(te)
    return (torch.from_numpy(xtr), torch.from_numpy(ytr).long(),
            torch.from_numpy(xte), torch.from_numpy(yte).long())


def partition_per_client(y, K, alpha, rng, C=10):
    """Hsu et al. style: each client draws its own class mix from Dir(alpha)
    and gets about len(y)/K images. Every client is non-empty."""
    pools = [list(rng.permutation(np.where(y == c)[0])) for c in range(C)]
    per = len(y) // K
    parts = []
    for _ in range(K):
        counts = rng.multinomial(per, rng.dirichlet(alpha * np.ones(C)))
        ids = []
        for c in range(C):
            for _ in range(min(counts[c], len(pools[c]))):
                ids.append(pools[c].pop())
        while len(ids) < per:  # a popular class ran out: fill from what is left
            avail = [c for c in range(C) if pools[c]]
            if not avail:
                break
            ids.append(pools[int(rng.choice(avail))].pop())
        parts.append(np.array(ids))
    return parts


def partition_per_class(y, K, alpha, rng, C=10, tries=50):
    """Paper text: for each class, shares over clients ~ Dir(alpha).
    With K=100 and small alpha many clients end up empty, so this can fail."""
    for _ in range(tries):
        idx = [[] for _ in range(K)]
        for c in range(C):
            ids = rng.permutation(np.where(y == c)[0])
            cuts = (np.cumsum(rng.dirichlet(alpha * np.ones(K))) * len(ids)).astype(int)[:-1]
            for k, part in enumerate(np.split(ids, cuts)):
                idx[k] += part.tolist()
        if min(len(i) for i in idx) >= 10:
            return [np.array(i) for i in idx]
    raise RuntimeError("per_class partition left clients with fewer than 10 images; "
                       "use --partition per_client or a larger alpha")


def local_tests(parts, ytr, yte, rng, n_test=200, C=10):
    pools = [np.where(yte == c)[0] for c in range(C)]
    out = []
    for ids in parts:
        p = np.bincount(ytr[ids], minlength=C) / len(ids)
        counts = rng.multinomial(n_test, p)
        sel = [rng.choice(pools[c], size=min(counts[c], len(pools[c])), replace=False)
               for c in range(C) if counts[c] > 0]
        out.append(np.concatenate(sel))
    return out


# --------------------------------------------------------------------------
# model and vector helpers. Parameter order is body first, then head.
# --------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, nc=10):
        super().__init__()

        def blk(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(), nn.MaxPool2d(2)]
        self.body = nn.Sequential(*blk(3, 32), *blk(32, 64), *blk(64, 128),
                                  nn.Flatten(), nn.Linear(2048, 256), nn.ReLU())
        self.head = nn.Linear(256, nc)

    def forward(self, x):
        return self.head(self.body(x))


def get_vec(m):
    return torch.cat([p.data.reshape(-1) for p in m.parameters()])


def set_vec(m, v):
    i = 0
    for p in m.parameters():
        n = p.numel()
        p.data.copy_(v[i:i + n].view_as(p))
        i += n


def clip_norm(v, C):
    return v * min(1.0, C / (v.norm().item() + 1e-12))


def sq8(x):
    """Unbiased stochastic 8-bit quantization with one scale for the vector."""
    m = x.abs().max()
    if m == 0:
        return x.clone()
    s = m / 127.0
    y = x / s
    lo = torch.floor(y)
    q = lo + (torch.rand_like(y) < (y - lo)).float()
    return q.clamp(-127, 127) * s


def sq8_tensorwise(v, sizes):
    out = torch.empty_like(v)
    i = 0
    for n in sizes:
        out[i:i + n] = sq8(v[i:i + n])
        i += n
    return out


def make_labels(score, explore, tie_noise=True):
    """Tier labels 0 (none), 1, 2, 3 from the released global update.
    Each tier: (1-explore) of its slots go to the largest |score| among free
    entries, the rest to random free entries."""
    d = score.numel()
    labels = torch.zeros(d, dtype=torch.int8, device=score.device)
    free = torch.ones(d, dtype=torch.bool, device=score.device)
    s = score.abs()
    if tie_noise and explore > 0:
        s = s + 1e-12 * torch.rand(d, device=score.device)
    for tier, f in enumerate(TIER_FRACS, start=1):
        n = int(f * d)
        n_rand = int(explore * n)
        n_top = n - n_rand
        top = torch.topk(s.masked_fill(~free, -1.0), n_top).indices
        labels[top] = tier
        free[top] = False
        if n_rand > 0:
            cand = torch.nonzero(free).squeeze(1)
            pick = cand[torch.randperm(cand.numel(), device=score.device)[:n_rand]]
            labels[pick] = tier
            free[pick] = False
    return labels


# --------------------------------------------------------------------------
# local training
# --------------------------------------------------------------------------
def train_plain(model, X, Y, epochs, bs, lr, prox_ref=None, mu=0.0):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[b]), Y[b])
            if mu > 0:
                loss = loss + 0.5 * mu * sum(((p - r) ** 2).sum()
                                             for p, r in zip(model.parameters(), prox_ref))
            loss.backward()
            opt.step()


def train_dp(model, X, Y, epochs, bs, lr, C, sigma):
    """DP-SGD with Poisson sampling, per-example clipping, Gaussian noise.
    Applied to body and head together. Returns (steps, sample_rate)."""
    n = len(X)
    q = min(1.0, bs / n)
    steps = max(1, int(round(1.0 / q))) * epochs
    names = [k for k, _ in model.named_parameters()]

    def loss_fn(params, x, y):
        out = functional_call(model, params, (x.unsqueeze(0),))
        return F.cross_entropy(out, y.unsqueeze(0))
    gfn = vmap(grad(loss_fn), in_dims=(None, 0, 0))
    for _ in range(steps):
        idx = torch.nonzero(torch.rand(n, device=X.device) < q).squeeze(1)
        params = {k: v.detach() for k, v in model.named_parameters()}
        if idx.numel() > 0:
            g = gfn(params, X[idx], Y[idx])
            norms = torch.sqrt(sum((g[k].reshape(idx.numel(), -1) ** 2).sum(1) for k in names))
            sc = (C / (norms + 1e-6)).clamp(max=1.0)
            summed = {k: (g[k] * sc.view(-1, *[1] * (g[k].dim() - 1))).sum(0) for k in names}
        else:
            summed = {k: torch.zeros_like(v) for k, v in params.items()}
        with torch.no_grad():
            for k, p in model.named_parameters():
                p -= lr * (summed[k] + sigma * C * torch.randn_like(p)) / (q * n)
    return steps, q


# --------------------------------------------------------------------------
# privacy accounting (Opacus RDP analysis)
# --------------------------------------------------------------------------
class RDP:
    def __init__(self):
        try:
            from opacus.accountants.analysis import rdp as an
        except ImportError as e:
            raise SystemExit("Opacus is needed for DP runs: pip install opacus") from e
        self.an = an
        self.orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
        self.rdp = np.zeros(len(self.orders))

    def add(self, q, sigma, steps):
        self.rdp = self.rdp + np.asarray(
            self.an.compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=self.orders))

    def eps(self, delta=DELTA):
        return float(self.an.get_privacy_spent(orders=self.orders, rdp=self.rdp, delta=delta)[0])


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def _acc(model, X, Y):
    return (model(X).argmax(1) == Y).float().mean().item()


def worst10(accs):
    a = np.sort(np.asarray(accs))
    return float(a[:max(1, int(math.ceil(0.1 * len(a))))].mean())


def eval_clients(work, theta, heads, scope, d, Xte, Yte):
    accs = []
    for k in range(len(Xte)):
        if heads is not None:
            set_vec(work, torch.cat([theta, heads[k]]))
        else:
            set_vec(work, theta)
        accs.append(_acc(work, Xte[k], Yte[k]))
    return 100 * float(np.mean(accs)), 100 * worst10(accs)


def eval_finetuned(work, theta, Xc, Yc, Xte, Yte, bs, lr):
    accs = []
    for k in range(len(Xte)):
        set_vec(work, theta)
        train_plain(work, Xc[k], Yc[k], 1, bs, lr)
        accs.append(_acc(work, Xte[k], Yte[k]))
    return 100 * float(np.mean(accs)), 100 * worst10(accs)


# --------------------------------------------------------------------------
# one federated run
# --------------------------------------------------------------------------
def run_method(method, a, env, seed, log=print):
    spec = {**DEFAULT_SPEC, **SPECS[method]}
    K, m = a.clients, a.m
    Xc, Yc, Xte, Yte = env["Xc"], env["Yc"], env["Xte"], env["Yte"]
    nk = np.array([len(x) for x in Xc], dtype=np.float64)
    tiers = env["tiers"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 1000 + 7)
    work = Net().to(DEV)
    vec0 = env["vec0"].clone()
    d = env["d"]
    scope, personal, comp = spec["scope"], spec["personal"], spec["comp"]
    theta = vec0[:d].clone() if scope == "body" else vec0.clone()
    L = theta.numel()
    sizes = env["body_sizes"] if scope == "body" else env["all_sizes"]
    heads = [vec0[d:].clone() for _ in range(K)] if personal else None
    resid, labels = {}, None
    rdp_clients = [RDP() for _ in range(K)] if spec["dp"] == "record" else None
    rdp_server = RDP() if spec["dp"] == "client" else None
    dp_client, dp_record = spec["dp"] == "client", spec["dp"] == "record"
    cum_mb, cum_sec, hist = 0.0, 0.0, []
    use_ft = (method == "fedavg") and not a.no_ft

    if comp == "prop":
        labels = make_labels(torch.zeros(L, device=DEV), spec["explore"])

    t0 = time.time()
    for t in range(1, a.rounds + 1):
        if dp_client:
            sel = np.nonzero(rng.random(K) < m / K)[0]
        else:
            sel = rng.choice(K, m, replace=False)
        # ---- what the server sends down (one broadcast) ----
        if comp == "prop" and not spec["dense_down"]:
            recv = sq8_tensorwise(theta, sizes)
            down_bytes = L * 1.0 + L * 0.25 + 4 * len(sizes)   # 8-bit body + 2-bit labels
        elif comp == "prop":
            recv = theta
            down_bytes = L * 4.0 + L * 0.25                      # 32-bit body + 2-bit labels
        else:
            recv = theta
            down_bytes = L * 4.0
        ups, round_t, upd = [], 0.0, []
        for k in sel:
            k = int(k)
            start = torch.cat([recv, heads[k]]) if personal else recv
            set_vec(work, start)
            ref = [p.detach().clone() for p in work.parameters()] if spec["prox"] > 0 else None
            if dp_record:
                steps, q = train_dp(work, Xc[k], Yc[k], a.epochs, a.bs, a.lr_dp,
                                    a.clip_record, a.sigma_record)
                rdp_clients[k].add(q, a.sigma_record, steps)
            else:
                train_plain(work, Xc[k], Yc[k], a.epochs, a.bs, a.lr, ref, spec["prox"])
            newv = get_vec(work)
            if personal:
                heads[k] = newv[d:].clone()
            delta = newv[:L] - recv if scope == "body" else newv - recv

            # ---- compress what goes up ----
            if comp == "none":
                v, up_bytes = delta, L * 4.0
            elif comp == "qsgd":
                v, up_bytes = sq8_tensorwise(delta, sizes), L * 1.0 + 4 * len(sizes)
            elif comp == "topk":
                u = delta + resid.get(k, 0.0)
                kk = max(1, int(0.10 * L))
                idx = torch.topk(u.abs(), kk).indices
                v = torch.zeros_like(u)
                v[idx] = u[idx]
                resid[k] = u - v
                up_bytes = kk * 8.0                                # 4-byte value + 4-byte index
            else:  # proposed
                u = delta + resid.get(k, 0.0) if spec["leftovers"] else delta
                if dp_client:
                    u = clip_norm(u, a.clip_client)
                tier = 1 if spec["uniform"] else int(tiers[k])
                mask = (labels > 0) & (labels <= tier)
                vq = sq8(u[mask])
                if dp_client:
                    vq = clip_norm(vq, a.clip_client)
                v = torch.zeros_like(u)
                v[mask] = vq
                if spec["leftovers"]:
                    resid[k] = u - v
                up_bytes = mask.sum().item() * 1.0 + 4
            ups.append(v)
            upd.append(k)
            cum_mb += (down_bytes + up_bytes) / 1e6
            mbps = TIER_MBPS[int(tiers[k]) - 1]
            round_t = max(round_t, down_bytes * 8 / (2 * mbps * 1e6) + up_bytes * 8 / (mbps * 1e6))
        cum_sec += round_t
        # ---- server update ----
        if dp_client:
            noise = torch.randn(L, device=DEV) * a.sigma_client * a.clip_client
            if not spec["noise_all"]:
                noise = noise * (labels > 0).float()
            total = sum(ups) if ups else torch.zeros(L, device=DEV)
            agg = (total + noise) / m
            rdp_server.add(m / K, a.sigma_client, 1)
        elif ups:
            w = nk[upd] / nk[upd].sum()
            agg = sum(float(wi) * vi for wi, vi in zip(w, ups))
        else:
            agg = torch.zeros(L, device=DEV)
        theta = theta + agg
        if comp == "prop":
            labels = make_labels(agg, spec["explore"])
        # ---- evaluate ----
        if t % a.eval_every == 0 or t == a.rounds:
            acc, w10 = eval_clients(work, theta, heads, scope, d, Xte, Yte)
            row = dict(round=t, mb=cum_mb, sec=cum_sec, acc=acc, worst10=w10)
            if use_ft:
                row["acc_ft"], row["worst10_ft"] = eval_finetuned(
                    work, theta, Xc, Yc, Xte, Yte, a.bs, a.lr)
            hist.append(row)
            log(f"  [{method} seed {seed}] round {t:4d}  acc {acc:5.1f}  worst10 {w10:5.1f}  "
                f"MB {cum_mb:9.1f}  sim-s {cum_sec:8.1f}  wall {time.time() - t0:5.0f}s")
    eps = None
    if dp_record:
        eps = max(r.eps() for r, c in zip(rdp_clients, range(K)) if r.rdp.any())
    if dp_client:
        eps = rdp_server.eps()
    return dict(method=method, alpha=a.alpha, seed=seed, eps=eps, history=hist,
                mean_round_sec=cum_sec / a.rounds)


def run_centralized(a, env, seed, log=print):
    torch.manual_seed(seed)
    model = Net().to(DEV)
    set_vec(model, env["vec0"])
    X, Y = env["Xtr"], env["Ytr"]
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    n = len(X)
    for ep in range(a.cent_epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            F.cross_entropy(model(X[b]), Y[b]).backward()
            opt.step()
    accs = [_acc(model, env["Xte"][k], env["Yte"][k]) for k in range(a.clients)]
    acc, w10 = 100 * float(np.mean(accs)), 100 * worst10(accs)
    log(f"  [centralized seed {seed}] acc {acc:.1f}  worst10 {w10:.1f}")
    return dict(method="centralized", alpha=a.alpha, seed=seed, eps=None,
                history=[dict(round=a.cent_epochs, mb=0.0, sec=0.0, acc=acc, worst10=w10)],
                mean_round_sec=0.0)


def build_env(a, seed, data):
    xtr, ytr, xte, yte = data
    rng = np.random.default_rng(seed)
    ytr_np, yte_np = ytr.numpy(), yte.numpy()
    part_fn = partition_per_client if a.partition == "per_client" else partition_per_class
    parts = part_fn(ytr_np, a.clients, a.alpha, rng)
    tests = local_tests(parts, ytr_np, yte_np, rng)
    torch.manual_seed(seed)
    net = Net()
    d = sum(p.numel() for p in net.body.parameters())
    env = dict(
        Xc=[xtr[i].to(DEV) for i in parts], Yc=[ytr[i].to(DEV) for i in parts],
        Xte=[xte[i].to(DEV) for i in tests], Yte=[yte[i].to(DEV) for i in tests],
        Xtr=xtr.to(DEV), Ytr=ytr.to(DEV),
        tiers=rng.integers(1, 4, size=a.clients),
        vec0=get_vec(net).to(DEV), d=d,
        body_sizes=[p.numel() for p in net.body.parameters()],
        all_sizes=[p.numel() for p in net.parameters()],
    )
    return env


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------
def _final(h, key, last=3):
    return float(np.mean([e[key] for e in h[-last:]]))


def _reach(h, key, target):
    for e in h:
        if e[key] >= target:
            return e
    return None


def _ms(vals, nd=1):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals))


def summarize(out_dir):
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out_dir, "*.json")))]
    if not runs:
        raise SystemExit(f"no .json logs in {out_dir}")
    alphas = sorted({r["alpha"] for r in runs})
    for alpha in alphas:
        R = {}
        for r in runs:
            if r["alpha"] == alpha:
                R.setdefault(r["method"], {})[r["seed"]] = r
        seeds = sorted(R.get("fedavg", {}).keys())
        rows = {}
        for meth in TABLE4_ORDER + TABLE5_ORDER[1:]:
            src = "fedavg" if meth == "fedavg_ft" else meth
            if src not in R:
                continue
            if meth == "fedavg_ft" and not all("acc_ft" in r["history"][-1] for r in R[src].values()):
                continue   # FedAvg was run with --no_ft
            ak, wk = ("acc_ft", "worst10_ft") if meth == "fedavg_ft" else ("acc", "worst10")
            acc, w10, sav, tim, ext, eps, spr, nreach = [], [], [], [], [], [], [], 0
            for s, r in R[src].items():
                h = r["history"]
                acc.append(_final(h, ak))
                w10.append(_final(h, wk))
                spr.append(r["mean_round_sec"])
                if r["eps"] is not None:
                    eps.append(r["eps"])
                if s in R.get("fedavg", {}) and meth != "centralized":
                    F_ = R["fedavg"][s]["history"]
                    target = 0.9 * _final(F_, "acc")
                    e, ef = _reach(h, ak, target), _reach(F_, "acc", target)
                    if e is not None and ef is not None:
                        nreach += 1
                        sav.append(100 * (1 - e["mb"] / ef["mb"]) if ef["mb"] > 0 else 0.0)
                        tim.append(e["sec"])
                        ext.append(100 * (e["round"] / ef["round"] - 1))
            rows[meth] = dict(acc=_ms(acc), w10=_ms(w10), sav=_ms(sav), tim=_ms(tim),
                              ext=_ms(ext), eps=_ms(eps), spr=_ms(spr),
                              reached=nreach, n=len(R[src]))

        def f(x, nd=1, tex=False):
            if x is None:
                return "--"
            return (f"{x[0]:.{nd}f} $\\pm$ {x[1]:.{nd}f}" if tex else f"{x[0]:.{nd}f} ± {x[1]:.{nd}f}")

        def tag(rw):
            return "" if (rw["reached"] == rw["n"] or rw["reached"] == 0 and rw["sav"] is None and rw["n"] == len(seeds) and rw["tim"] is None and rw["acc"] is not None and rw["spr"] == (0.0, 0.0)) else f" ({rw['reached']}/{rw['n']} seeds reached target)"

        base = os.path.join(out_dir, f"tables_alpha{alpha}")
        with open(base + ".md", "w") as fh, open(base + ".tex", "w") as ft:
            fh.write(f"## Table 4: CIFAR-10, skew {alpha}, {len(seeds)} seeds, mean ± std\n\n")
            fh.write("| Method | Avg. acc. (%) | Worst 10% (%) | Data saved (%) | Time to target (s) | Extra rounds (%) | Privacy budget | Sim. s/round |\n|---|---|---|---|---|---|---|---|\n")
            for m_ in TABLE4_ORDER:
                if m_ not in rows:
                    continue
                rw = rows[m_]
                fh.write(f"| {NAMES[m_]} | {f(rw['acc'])} | {f(rw['w10'])} | {f(rw['sav'])} | {f(rw['tim'])} | "
                         f"{f(rw['ext'])} | {f(rw['eps'], 2)} | {f(rw['spr'], 2)} |{tag(rw)}\n")
                ft.write(f"{NAMES[m_]} & {f(rw['acc'], tex=True)} & {f(rw['w10'], tex=True)} & {f(rw['sav'], tex=True)} & "
                         f"{f(rw['tim'], tex=True)} & {f(rw['ext'], tex=True)} & {f(rw['eps'], 2, tex=True)}\\\\\n")
            fh.write("\n## Table 5: ablations\n\n| Variant | Avg. (%) | Worst 10% (%) |\n|---|---|---|\n")
            ft.write("% ---- ablations ----\n")
            for m_ in TABLE5_ORDER:
                if m_ not in rows:
                    continue
                rw = rows[m_]
                name = "Full method" if m_ == "proposed" else NAMES[m_]
                fh.write(f"| {name} | {f(rw['acc'])} | {f(rw['w10'])} |\n")
                ft.write(f"{name} & {f(rw['acc'], tex=True)} & {f(rw['w10'], tex=True)}\\\\\n")
        print(open(base + ".md").read())
        print(f"(also wrote {base}.md and {base}.tex)")


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summarize", metavar="DIR", help="build tables from logs in DIR and exit")
    p.add_argument("--methods", nargs="+", default=["all"],
                   help="method names, or: table4 / ablation / all")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--clients", type=int, default=100)
    p.add_argument("--m", type=int, default=10, help="clients per round")
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--lr_dp", type=float, default=0.05)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--clip_client", type=float, default=1.0)
    p.add_argument("--sigma_client", type=float, default=0.5)
    p.add_argument("--clip_record", type=float, default=1.0)
    p.add_argument("--sigma_record", type=float, default=1.0)
    p.add_argument("--cent_epochs", type=int, default=30)
    p.add_argument("--partition", choices=["per_client", "per_class"], default="per_client")
    p.add_argument("--no_ft", action="store_true", help="skip the FedAvg + fine-tuning evaluation")
    p.add_argument("--synthetic", action="store_true", help="fake data, only to check the code runs")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    if a.summarize:
        summarize(a.summarize)
        return
    methods = []
    for x in a.methods:
        methods += GROUPS.get(x, [x])
    methods = list(dict.fromkeys(methods))
    if any(m not in SPECS and m != "centralized" for m in methods):
        raise SystemExit(f"unknown method in {methods}; choose from {sorted(SPECS) + ['centralized']}")
    if "fedavg" not in methods:
        print("note: add 'fedavg' to --methods, the summary needs it for the target accuracy")
    os.makedirs(a.out, exist_ok=True)
    print(f"device {DEV}, methods {methods}")
    data = load_data(a.data_root, a.synthetic)
    for seed in a.seeds:
        env = build_env(a, seed, data)
        for meth in methods:
            fn = os.path.join(a.out, f"{meth}_a{a.alpha}_s{seed}.json")
            if os.path.exists(fn):
                print(f"skip {fn} (exists)")
                continue
            print(f"== {meth}  alpha {a.alpha}  seed {seed}")
            res = run_centralized(a, env, seed) if meth == "centralized" else run_method(meth, a, env, seed)
            res["args"] = {k: v for k, v in vars(a).items()}
            json.dump(res, open(fn, "w"))
    print("done. Now run: python fl_privacy_experiments.py --summarize", a.out)


if __name__ == "__main__":
    main()
