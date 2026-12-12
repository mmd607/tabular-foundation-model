"""The benchmark behind the README.

    pretrain     the PFN on the full prior, and an ablation trained without the tree family
    compare      PFN (single pass, and 8-member ensemble) vs logistic regression, k-NN, random forest and
                 histogram gradient boosting, on 7 task families x 6 training-set sizes:
                 4 families drawn from the prior (held-out seeds) and 3 the PFN never saw
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import torch
from sklearn.datasets import make_circles, make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .priors import FAMILIES, sample
from .train import device_default, predict_proba, pretrain

STAGES = ["pretrain", "compare"]
OUT_OF_PRIOR = ["sklearn make_classification", "circles + noise features", "parity (XOR) + noise features"]


def tasks(family, n_tasks, n_train, n_test, seed):
    """Yields (Xtr, ytr, Xte, yte, n_classes)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    if family in FAMILIES:
        g = torch.Generator().manual_seed(seed)
        x, y, f, c, _ = sample(n_tasks, n, g, torch.device("cpu"), families=[family])
        for i in range(n_tasks):
            X, Y = x[i, :, :int(f[i])].numpy(), y[i].numpy()
            yield X[:n_train], Y[:n_train], X[n_train:], Y[n_train:], int(c[i])
        return
    for _ in range(n_tasks):
        fdim = int(rng.integers(4, 11))
        if family == "sklearn make_classification":
            c = int(rng.integers(2, 5))
            inf = int(rng.integers(2, fdim + 1))
            X, Y = make_classification(n, fdim, n_informative=inf, n_redundant=0, n_classes=c, n_clusters_per_class=1 if c > 2 else 2,
                                       flip_y=0.05, class_sep=rng.uniform(0.5, 1.5), random_state=int(rng.integers(1 << 30)))
        elif family == "circles + noise features":
            c = 2
            X2, Y = make_circles(n, noise=0.08, factor=rng.uniform(0.3, 0.7), random_state=int(rng.integers(1 << 30)))
            X = np.concatenate([X2, rng.normal(size=(n, fdim - 2))], 1)
        else:
            c = 2
            X = rng.normal(size=(n, fdim))
            Y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
            Y = np.where(rng.random(n) < 0.05, 1 - Y, Y)
        p = rng.permutation(fdim)
        X = X[:, p].astype(np.float32)
        yield X[:n_train], Y[:n_train], X[n_train:], Y[n_train:], c


def baselines(n):
    k = max(1, min(7, n // 4))
    return {"Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "k-NN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(k)),
            "Random forest": lambda: RandomForestClassifier(200, n_jobs=-1, random_state=0),
            "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0)}


def _full_proba(clf, X, c):
    p = clf.predict_proba(X)
    out = np.zeros((len(X), c))
    out[:, clf.classes_] = p
    return out


def score(p, y, c):
    p = np.clip(p, 1e-6, 1)
    p = p / p.sum(1, keepdims=True)
    acc = float((p.argmax(1) == y).mean())
    ll = float(log_loss(y, p, labels=list(range(c))))
    try:
        auc = float(roc_auc_score(y, p[:, 1]) if c == 2 else roc_auc_score(y, p, multi_class="ovr", labels=list(range(c))))
    except ValueError:
        auc = float("nan")
    return acc, ll, auc


def run(quick=False, device=None, log=print, only=None, steps=None):
    dev = device or device_default()
    stages = only or STAGES
    S = steps or (60 if quick else 20000)
    res = dict(config=dict(device=str(dev), steps=S), seconds={})
    t0 = time.time()
    log("== pretrain")
    pfn, info = pretrain(dev, steps=S, d=64 if quick else 256, layers=2 if quick else 6, log=log, label="PFN (full prior)")
    abl, info_abl = pretrain(dev, steps=S, families=[f for f in FAMILIES if f != "tree"], d=64 if quick else 256,
                             layers=2 if quick else 6, log=log, label="PFN (no tree prior)")
    res["pretrain"] = dict(full=info, no_tree=info_abl)
    res["seconds"]["pretrain"] = time.time() - t0

    if "compare" in stages:
        t0 = time.time(); log("== compare")
        rows = []
        sizes = (16, 64) if quick else (16, 32, 64, 128, 256, 512)
        n_tasks = 2 if quick else 40
        warnings.filterwarnings("ignore")
        for fam in FAMILIES + OUT_OF_PRIOR:
            for n in sizes:
                acc = {}
                for ti, (Xtr, ytr, Xte, yte, c) in enumerate(tasks(fam, n_tasks, n, 256, seed=10_000 + n)):
                    methods = dict(baselines(n))
                    methods["PFN"] = None
                    methods["PFN, 8-member ensemble"] = None
                    methods["PFN without tree prior"] = None
                    for name in methods:
                        t = time.perf_counter()
                        if name.startswith("PFN"):
                            model = abl if "without" in name else pfn
                            p = predict_proba(model, Xtr, ytr, Xte, c, ensemble=8 if "ensemble" in name else 1, seed=ti)
                        elif len(np.unique(ytr)) < 2:
                            p = np.tile(np.bincount(ytr, minlength=c) / len(ytr), (len(Xte), 1))
                        else:
                            clf = methods[name]().fit(Xtr, ytr)
                            p = _full_proba(clf, Xte, c)
                        sec = time.perf_counter() - t
                        a, ll, auc = score(p, yte, c)
                        rows.append(dict(family=fam, n_train=n, task=ti, method=name, acc=a, logloss=ll, auc=auc, seconds=sec,
                                         in_prior=fam in FAMILIES))
                        acc.setdefault(name, []).append(a)
                log(f"  {fam:30s} n={n:4d}  " + "  ".join(f"{k.split(',')[0][:12]} {np.mean(v):.3f}" for k, v in acc.items()))
        res["compare"] = rows
        res["seconds"]["compare"] = time.time() - t0
    res["total_seconds"] = sum(res["seconds"].values())
    return res
