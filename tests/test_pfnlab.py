import numpy as np
import torch

from pfnlab.experiments import FAMILIES, OUT_OF_PRIOR, score, tasks
from pfnlab.model import PFN
from pfnlab.priors import C_MAX, F_MAX, sample
from pfnlab.train import predict_proba, pretrain

CPU = torch.device("cpu")


def test_prior_shapes_padding_and_labels():
    g = torch.Generator().manual_seed(0)
    x, y, f, c, fam = sample(64, 100, g, CPU)
    assert x.shape == (64, 100, F_MAX) and y.shape == (64, 100)
    for i in range(64):
        assert (x[i, :, int(f[i]):] == 0).all()
        assert int(y[i].max()) < int(c[i])
    assert set(fam.tolist()) == {0, 1, 2, 3}
    # most datasets use more than one class
    assert np.mean([len(torch.unique(y[i])) > 1 for i in range(64)]) > 0.8


def test_pfn_is_row_order_invariant_and_test_rows_are_independent():
    torch.manual_seed(0)
    m = PFN(d=32, layers=2).eval()
    g = torch.Generator().manual_seed(1)
    x, y, f, c, _ = sample(2, 40, g, CPU)
    out = m(x, y[:, :30], f, c)
    p = torch.randperm(30)
    xp = torch.cat([x[:, p], x[:, 30:]], 1)
    assert torch.allclose(out, m(xp, y[:, p], f, c), atol=1e-5)
    out_one = m(torch.cat([x[:, :30], x[:, 33:34]], 1), y[:, :30], f, c)
    assert torch.allclose(out[:, 3], out_one[:, 0], atol=1e-5)


def test_predict_proba_and_scores():
    m = PFN(d=32, layers=1).eval()
    rng = np.random.default_rng(0)
    Xtr, ytr, Xte = rng.normal(size=(20, 3)).astype(np.float32), rng.integers(0, 3, 20), rng.normal(size=(7, 3)).astype(np.float32)
    for e in (1, 4):
        p = predict_proba(m, Xtr, ytr, Xte, 3, ensemble=e)
        assert p.shape == (7, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
    acc, ll, auc = score(np.eye(3)[[0, 1, 2]], np.array([0, 1, 2]), 3)
    assert acc == 1.0 and ll < 1e-4 and auc == 1.0


def test_every_task_family_generates_valid_tables():
    for fam in FAMILIES + OUT_OF_PRIOR:
        for Xtr, ytr, Xte, yte, c in tasks(fam, 2, 16, 10, seed=3):
            assert Xtr.shape[0] == 16 and Xte.shape[0] == 10 and Xtr.shape[1] <= F_MAX
            assert ytr.max() < c <= C_MAX and yte.max() < c


def test_pretraining_reduces_validation_loss():
    _, info = pretrain(CPU, steps=120, d=32, layers=1, lr=1e-3, tokens=4096, log=None)
    assert info["curve"][-1]["val_loss"] < info["curve"][0]["val_loss"] - 0.05
