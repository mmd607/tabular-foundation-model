"""The prior: a generator of random classification datasets, vectorised so that a GPU can produce millions.

Every dataset in a batch gets its own number of features (2..F_MAX, the rest zero-padded), number of classes
(2..C_MAX), feature correlations, label mechanism and noise. Families:

    mlp      labels = argmax of a random 1-hidden-layer tanh network of correlated Gaussian features, plus
             Gumbel noise (TabPFN's structural-causal-model prior, simplified)
    linear   the same with no hidden layer: multinomial logistic data
    tree     labels from a random axis-aligned decision tree of depth 3, with random label flips
    smooth   labels = argmax of random Fourier features (a draw from an approximate Gaussian process)

A transformer trained on these learns to approximate the posterior predictive p(y | x, D) of the prior
(Mueller et al. 2022, "Transformers can do Bayesian inference"; Hollmann et al. 2023, TabPFN).
"""
from __future__ import annotations

import math

import torch

F_MAX, C_MAX = 10, 4
FAMILIES = ["mlp", "linear", "tree", "smooth"]


def _features(B, n, f, g, dev):
    """Correlated Gaussian features, some made heavy-tailed or discretised; zero beyond each dataset's f."""
    z = torch.randn(B, n, F_MAX, device=dev, generator=g)
    L = torch.randn(B, F_MAX, F_MAX, device=dev, generator=g) * (torch.rand(B, 1, 1, device=dev, generator=g) * 0.6)
    L = L + torch.eye(F_MAX, device=dev)
    x = z @ L
    kind = torch.randint(0, 4, (B, 1, F_MAX), device=dev, generator=g)
    x = torch.where(kind == 1, torch.sinh(x / 2), x)                 # heavy tails
    x = torch.where(kind == 2, torch.round(x * 1.5) / 1.5, x)        # ordinal / discretised
    return x * (torch.arange(F_MAX, device=dev)[None, None] < f[:, None, None])


def _mask_classes(logits, c):
    k = torch.arange(C_MAX, device=logits.device)
    return logits.masked_fill(k[None, None] >= c[:, None, None], float("-inf"))


def sample(B, n, g, dev, families=FAMILIES, f=None, c=None):
    """B datasets of n rows: x (B, n, F_MAX), y (B, n), f (B,), c (B,), family index (B,)."""
    f = torch.randint(2, F_MAX + 1, (B,), device=dev, generator=g) if f is None else f
    c = torch.randint(2, C_MAX + 1, (B,), device=dev, generator=g) if c is None else c
    fam_ids = torch.tensor([FAMILIES.index(x) for x in families], device=dev)
    fam = fam_ids[torch.randint(0, len(fam_ids), (B,), device=dev, generator=g)]
    x = _features(B, n, f, g, dev)
    xs = x / (x.std(1, keepdim=True) + 1e-6)
    temp = torch.exp(torch.empty(B, 1, 1, device=dev).uniform_(math.log(0.05), math.log(1.0), generator=g))
    logits = torch.zeros(B, n, C_MAX, device=dev)

    # mlp / linear
    H = 16
    W1 = torch.randn(B, F_MAX, H, device=dev, generator=g) * torch.rsqrt(f.float())[:, None, None] * 2
    b1 = torch.randn(B, 1, H, device=dev, generator=g)
    W2 = torch.randn(B, H, C_MAX, device=dev, generator=g)
    mlp = torch.tanh(xs @ W1 + b1) @ W2
    Wl = torch.randn(B, F_MAX, C_MAX, device=dev, generator=g) * torch.rsqrt(f.float())[:, None, None] * 2
    lin = xs @ Wl
    # smooth: random Fourier features
    R = 32
    Om = torch.randn(B, F_MAX, R, device=dev, generator=g) * torch.rsqrt(f.float())[:, None, None] * 1.5
    ph = torch.rand(B, 1, R, device=dev, generator=g) * 2 * math.pi
    Wr = torch.randn(B, R, C_MAX, device=dev, generator=g) * math.sqrt(2.0 / R) * 3
    smooth = torch.cos(xs @ Om + ph) @ Wr
    for i, v in ((0, mlp), (1, lin), (3, smooth)):
        logits = torch.where((fam == i)[:, None, None], v, logits)
    gumbel = -torch.log(-torch.log(torch.rand(B, n, C_MAX, device=dev, generator=g).clamp(1e-9, 1 - 1e-9)))
    y = _mask_classes(logits / temp * 0.3 + gumbel * 0.3, c).argmax(-1)

    # tree: depth-3 axis-aligned tree, 7 internal nodes, 8 leaves
    feat = (torch.rand(B, 7, device=dev, generator=g) * f[:, None]).long()
    thr = torch.randn(B, 7, device=dev, generator=g) * 0.7
    leaf = (torch.rand(B, 8, device=dev, generator=g) * c[:, None]).long()
    node = torch.zeros(B, n, dtype=torch.long, device=dev)
    for _ in range(3):
        fi = feat.gather(1, node)                                     # (B, n)
        xv = xs.gather(2, fi[..., None]).squeeze(-1)
        node = 2 * node + 1 + (xv > thr.gather(1, node)).long()
    yt = leaf.gather(1, node - 7)
    flip = torch.rand(B, n, device=dev, generator=g) < (torch.rand(B, 1, device=dev, generator=g) * 0.15)
    rand_lab = (torch.rand(B, n, device=dev, generator=g) * c[:, None]).long()
    yt = torch.where(flip, rand_lab, yt)
    y = torch.where((fam == 2)[:, None], yt, y)
    return x, y, f, c, fam
