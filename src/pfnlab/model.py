"""A prior-fitted network: one transformer forward pass maps (training set, test inputs) to test predictions.

Each row is a token: its features are embedded, and training rows also get their label embedded. Training
rows attend to each other; test rows attend only to training rows (never to each other), so each test
prediction depends on the training set and its own features alone, and the model is invariant to the order
of the rows. Features are standardised per dataset with training-set statistics and zero-padded to F_MAX,
rescaled by F_MAX / f so the input scale does not depend on the number of features (as in TabPFN).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .priors import C_MAX, F_MAX


class Layer(nn.Module):
    def __init__(self, d, heads, d_ff):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, h, n_train):
        B, N, D = h.shape
        x = self.n1(h)
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(x[:, :n_train]).view(B, n_train, 2, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        h = h + self.o(y.transpose(1, 2).reshape(B, N, D))
        return h + self.ff(self.n2(h))


class PFN(nn.Module):
    def __init__(self, d=256, layers=6, heads=4, d_ff=512):
        super().__init__()
        self.x_emb = nn.Sequential(nn.Linear(F_MAX, d), nn.GELU(), nn.Linear(d, d))
        self.y_emb = nn.Embedding(C_MAX, d)
        self.layers = nn.ModuleList(Layer(d, heads, d_ff) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, C_MAX)

    @staticmethod
    def prepare(x, n_train, f):
        """Standardise with training statistics, clip outliers, rescale for the number of features."""
        tr = x[:, :n_train]
        m, s = tr.mean(1, keepdim=True), tr.std(1, keepdim=True) + 1e-6
        z = ((x - m) / s).clamp(-6, 6)
        z = z * (torch.arange(F_MAX, device=x.device)[None, None] < f[:, None, None])
        return z * (F_MAX / f.float())[:, None, None].sqrt()

    def forward(self, x, y_train, f, c):
        """x (B, n_train + n_test, F_MAX), y_train (B, n_train) -> logits (B, n_test, C_MAX), invalid classes -inf."""
        n_train = y_train.shape[1]
        h = self.x_emb(self.prepare(x, n_train, f))
        h = torch.cat([h[:, :n_train] + self.y_emb(y_train), h[:, n_train:]], 1)
        for layer in self.layers:
            h = layer(h, n_train)
        logits = self.head(self.norm(h[:, n_train:]))
        k = torch.arange(C_MAX, device=x.device)
        return logits.float().masked_fill(k[None, None] >= c[:, None, None], float("-inf"))
