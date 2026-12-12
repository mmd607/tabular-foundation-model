"""Pre-training on the prior, and the sklearn-style predict for a single real table."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import PFN
from .priors import C_MAX, F_MAX, FAMILIES, sample


def device_default():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


def pretrain(device, steps=20000, families=FAMILIES, d=256, layers=6, lr=3e-4, n_test=128, tokens=24576,
             seed=0, log=print, label="PFN"):
    """Each step draws a fresh batch of datasets; n_train is log-uniform in [8, 512] and the number of
    datasets per batch is chosen so that the batch holds about `tokens` rows."""
    torch.manual_seed(seed)
    model = PFN(d=d, layers=layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    g = torch.Generator(device=device).manual_seed(seed)
    gv = torch.Generator(device=device).manual_seed(seed + 999)
    val = [sample(64, 128 + 128, gv, device, families) for _ in range(4)]
    curve, t0, warm = [], time.time(), max(1, steps // 25)
    rng = np.random.default_rng(seed)
    for s in range(steps):
        f_ = s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        for gr in opt.param_groups:
            gr["lr"] = lr * max(f_, 0.02)
        n_tr = int(np.exp(rng.uniform(np.log(8), np.log(512))))
        B = max(4, tokens // (n_tr + n_test))
        x, y, f, c, _ = sample(B, n_tr + n_test, g, device, families)
        with _amp(device):
            logits = model(x, y[:, :n_tr], f, c)
        loss = F.cross_entropy(logits.reshape(-1, C_MAX), y[:, n_tr:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (s + 1) % max(1, steps // 20) == 0 or s == steps - 1:
            model.eval()
            with torch.no_grad(), _amp(device):
                vl = float(np.mean([F.cross_entropy(model(x, y[:, :128], f, c).reshape(-1, C_MAX), y[:, 128:].reshape(-1)).item()
                                    for x, y, f, c, _ in val]))
            model.train()
            curve.append(dict(step=s + 1, val_loss=vl, seconds=time.time() - t0))
            if log:
                log(f"    {label} step {s + 1}/{steps}  train {loss.item():.4f}  val {vl:.4f}  ({time.time() - t0:.0f}s)")
    model.eval()
    return model, dict(curve=curve, train_seconds=time.time() - t0, params=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def predict_proba(model, Xtr, ytr, Xte, n_classes, ensemble=1, seed=0):
    """One table: Xtr (n, f) numpy, ytr (n,) ints in [0, n_classes). Returns (n_test, n_classes) probabilities.
    ensemble > 1 averages over random feature orders and class relabellings (both are symmetries of the prior)."""
    dev = next(model.parameters()).device
    n, fdim = Xtr.shape
    assert fdim <= F_MAX and n_classes <= C_MAX
    rng = np.random.default_rng(seed)
    out = np.zeros((len(Xte), n_classes))
    for e in range(ensemble):
        fp = np.arange(fdim) if e == 0 else rng.permutation(fdim)
        cp = np.arange(n_classes) if e == 0 else rng.permutation(n_classes)     # true class k -> model class cp[k]
        X = np.zeros((1, n + len(Xte), F_MAX), np.float32)
        X[0, :n, :fdim] = Xtr[:, fp]
        X[0, n:, :fdim] = Xte[:, fp]
        yt = torch.as_tensor(cp[ytr][None], device=dev)
        with _amp(dev):
            logits = model(torch.as_tensor(X, device=dev), yt, torch.tensor([fdim], device=dev), torch.tensor([n_classes], device=dev))
        p = torch.softmax(logits[0, :, :n_classes].float(), -1).cpu().numpy()
        out += p[:, cp]
    return out / ensemble
