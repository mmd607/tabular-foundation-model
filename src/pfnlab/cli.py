"""pfnlab: a TabPFN-style tabular foundation model from scratch, against classical baselines.

    python -m pfnlab benchmark [--quick] [--out docs] [--steps 20000]
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import FAMILIES, OUT_OF_PRIOR, run  # noqa: E402

METHODS = ["Logistic regression", "k-NN", "Random forest", "Gradient boosting", "PFN", "PFN, 8-member ensemble"]
COL = dict(zip(METHODS + ["PFN without tree prior"], ["#9ca3af", "#a3a3a3", "#16a34a", "#ea580c", "#2563eb", "#1e3a8a", "#93c5fd"]))


def _curve(rows, method, key, fams):
    ns = sorted({r["n_train"] for r in rows})
    return ns, [np.nanmean([r[key] for r in rows if r["method"] == method and r["n_train"] == n and r["family"] in fams]) for n in ns]


def plot(res, path):
    rows = res["compare"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, fams, key, title in ((axes[0, 0], FAMILIES, "acc", "(a) Accuracy, tasks drawn from the prior (held out)"),
                                 (axes[0, 1], OUT_OF_PRIOR, "acc", "(b) Accuracy, task families the PFN never saw"),
                                 (axes[1, 0], FAMILIES + OUT_OF_PRIOR, "logloss", "(d) Log-loss, all families (lower is better)")):
        for m in METHODS:
            ns, v = _curve(rows, m, key, fams)
            ax.plot(ns, v, "o-", color=COL[m], lw=2.2 if m.startswith("PFN") else 1.2, label=m)
        ax.set(xscale="log", xlabel="training rows", ylabel="accuracy" if key == "acc" else "log-loss", title=title)
        ax.set_xscale("log", base=2)
        ax.legend(fontsize=7)

    ax = axes[0, 2]
    fams = FAMILIES + OUT_OF_PRIOR
    n0 = 64
    M = np.array([[np.mean([r["acc"] for r in rows if r["method"] == m and r["family"] == f and r["n_train"] == n0]) for f in fams] for m in METHODS])
    best = M.max(0)
    im = ax.imshow(M - best, cmap="Reds_r", vmin=-0.15, vmax=0, aspect="auto")
    for i in range(len(METHODS)):
        for j in range(len(fams)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, fontweight="bold" if M[i, j] == best[j] else None)
    ax.set_xticks(range(len(fams)), [f.replace(" + noise features", "\n+ noise").replace("sklearn ", "sklearn\n") for f in fams], fontsize=7)
    ax.set_yticks(range(len(METHODS)), METHODS, fontsize=8)
    ax.axvline(len(FAMILIES) - 0.5, color="black", lw=1.5)
    ax.set_title(f"(c) Accuracy by family at {n0} training rows (left of the line: in the prior)", fontsize=10)

    ax = axes[1, 1]
    for m in METHODS:
        ns, v = _curve(rows, m, "seconds", FAMILIES + OUT_OF_PRIOR)
        ax.plot(ns, v, "o-", color=COL[m], label=m)
    ax.set(xscale="log", yscale="log", xlabel="training rows", ylabel="seconds per table (fit + predict 256 rows)", title="(e) Cost per table")
    ax.set_xscale("log", base=2)
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    for key, lab, c in (("full", "full prior", "#2563eb"), ("no_tree", "prior without trees", "#93c5fd")):
        cv = res["pretrain"][key]["curve"]
        ax.plot([p["step"] for p in cv], [p["val_loss"] for p in cv], color=c, label=f"pre-training: {lab} (own validation set)")
    ax.set(xlabel="pre-training step", ylabel="validation cross-entropy on prior tasks", title="(f) Pre-training, and what leaving trees out of the prior costs")
    ns, a_full = _curve(rows, "PFN", "acc", ["tree"])
    _, a_abl = _curve(rows, "PFN without tree prior", "acc", ["tree"])
    _, a_gb = _curve(rows, "Gradient boosting", "acc", ["tree"])
    ins = ax.inset_axes([0.45, 0.35, 0.5, 0.4])
    ins.plot(ns, a_full, "o-", color="#2563eb", ms=3, label="PFN")
    ins.plot(ns, a_abl, "o--", color="#93c5fd", ms=3, label="PFN, no tree prior")
    ins.plot(ns, a_gb, "s:", color="#ea580c", ms=3, label="gradient boosting")
    ins.set_xscale("log", base=2); ins.set_title("accuracy on tree tasks", fontsize=8); ins.tick_params(labelsize=7)
    ins.legend(fontsize=6)
    ax.legend(fontsize=7, loc="upper right")

    fig.suptitle("A prior-fitted transformer vs classical tabular methods (40 tables per family and size, 256 test rows each)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="pfnlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--steps", type=int)
    a = p.parse_args(argv)
    res = run(quick=a.quick, steps=a.steps)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f)
    plot(res, os.path.join(a.out, "benchmark.png"))
    print(f"total {res['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
