# pfnlab: a TabPFN-style tabular foundation model, pre-trained on synthetic data only

A prior-fitted network (PFN) never trains on the table you give it. It is pre-trained once, on millions of *random* small classification datasets drawn from a prior. Afterwards, one forward pass takes a whole training set plus the test inputs and returns the test predictions: "fitting" a new table is inference, with no gradient steps. Müller et al. (2022) showed that such a network learns to approximate the Bayesian posterior predictive of its prior, and TabPFN (Hollmann et al. 2023, 2025) made it competitive with gradient-boosted trees on small tables.

This repository builds the whole pipeline from scratch in PyTorch at laptop scale: a prior, a transformer with the right attention structure, pre-training, and a comparison against logistic regression, k-NN, random forests and gradient boosting on 11,760 evaluations. Half of the test tables come from families the PFN has never seen.

**The prior** (`src/pfnlab/priors.py`) is vectorised on the GPU, so every training step draws a fresh batch of datasets. Each dataset gets its own number of features (2–10), number of classes (2–4), feature correlations, and per-feature transforms (heavy-tailed, discretised). Its labels come from one of four mechanisms:

| Family | Labels |
|---|---|
| mlp | argmax of a random one-hidden-layer tanh network, plus Gumbel noise (a simplified version of TabPFN's structural-causal-model prior) |
| linear | the same with no hidden layer: multinomial logistic data |
| tree | a random axis-aligned decision tree of depth 3, with random label flips |
| smooth | argmax of random Fourier features (an approximate Gaussian-process draw) |

**The model** (`src/pfnlab/model.py`). Each table row is a token: its features are embedded, and training rows also get their label embedded. In every layer, training rows attend to each other, while test rows attend only to training rows, never to each other. So each test prediction depends on the training set and its own features alone, and the output does not depend on row order. Features are standardised with training-set statistics and rescaled for the number of features. 6 layers, d = 256, 4 heads, 3.2 M parameters. Pre-training: 20,000 steps of about 24,000 rows each (training-set sizes log-uniform in 8–512), AdamW at 3 × 10⁻⁴, bf16. That takes about 30 minutes on one RTX 4050 laptop GPU.

**The comparison** (`src/pfnlab/experiments.py`). Seven task families × six training-set sizes (16 to 512 rows) × 40 tables, each with 256 test rows:

- **In the prior** (held-out draws): mlp, linear, tree, smooth.
- **Never seen in pre-training**: scikit-learn's `make_classification`, two concentric circles plus 2–8 pure-noise features, and an XOR (parity) of two features plus noise features.

Baselines are scikit-learn with default settings: logistic regression and k-NN (k = n / 4, at most 7) on standardised features, a 200-tree random forest, and `HistGradientBoostingClassifier`. Two PFN variants are also scored. An "8-member ensemble" averages predictions over random permutations of features and class labels, as TabPFN does. "PFN without tree prior" is a second model pre-trained on the prior with the tree family left out.

![Benchmark](docs/benchmark.png)

## 1. Tasks from the prior (held-out draws): accuracy by training-set size

| Training rows | Log. reg. | k-NN | Random forest | Grad. boosting | **PFN** | PFN, 8-member ensemble |
|---|---|---|---|---|---|---|
| 16 | 0.674 | 0.631 | 0.664 | 0.512* | **0.696** | 0.696 |
| 32 | 0.738 | 0.689 | 0.731 | 0.522* | **0.765** | 0.765 |
| 64 | 0.774 | 0.739 | 0.778 | 0.735 | **0.811** | 0.813 |
| 128 | 0.796 | 0.785 | 0.818 | 0.801 | **0.841** | 0.842 |
| 256 | 0.791 | 0.795 | 0.825 | 0.817 | **0.853** | 0.854 |
| 512 | 0.796 | 0.810 | 0.846 | 0.844 | **0.874** | 0.874 |

\* With its defaults (at least 20 rows per leaf), gradient boosting cannot split below about 40 rows and predicts the class prior. See the caveats.

- **On data like its prior, the PFN is best at every size**, 2–4 points above the best baseline, with no training and no tuning per table. This is what the theory predicts: a network that approximates the Bayesian posterior predictive should beat point-estimate learners on data from that prior.
- **Its probabilities are much better calibrated.** Mean log-loss over all in-prior tables is 0.471 for the PFN, against 0.635 for the random forest, 0.646 for logistic regression and 0.796 for gradient boosting.
- **The lead holds per family** (all sizes pooled): mlp 0.840 vs 0.821 for the best baseline, linear 0.828 vs 0.822 (logistic regression, the correct model for this family), smooth 0.747 vs 0.706. **The exception is the tree family**: a random forest gets 0.859 against the PFN's 0.812, even though tree-labelled data was a quarter of the PFN's pre-training. Sharp axis-aligned boundaries are what trees represent exactly and what a smooth attention model approximates.

## 2. Task families the PFN never saw

| Training rows | Log. reg. | k-NN | Random forest | Grad. boosting | **PFN** | PFN, 8-member ensemble |
|---|---|---|---|---|---|---|
| 16 | 0.538 | 0.540 | **0.581** | 0.449* | **0.581** | 0.580 |
| 32 | 0.574 | 0.596 | **0.675** | 0.458* | 0.674 | 0.673 |
| 64 | 0.586 | 0.666 | **0.770** | 0.662 | 0.759 | 0.760 |
| 128 | 0.589 | 0.709 | 0.833 | **0.845** | 0.806 | 0.807 |
| 256 | 0.586 | 0.756 | 0.873 | **0.893** | 0.852 | 0.855 |
| 512 | 0.600 | 0.795 | 0.906 | **0.918** | 0.885 | 0.885 |

By family, at 128 or more training rows:

| Family | Log. reg. | k-NN | Random forest | Grad. boosting | PFN |
|---|---|---|---|---|---|
| `make_classification` | 0.787 | 0.806 | 0.832 | 0.816 | **0.846** |
| circles + noise features | 0.485 | 0.757 | **0.967** | 0.949 | 0.920 |
| parity (XOR) + noise features | 0.503 | 0.697 | 0.813 | **0.891** | 0.778 |

- **Out of its prior, the PFN matches a random forest up to 64 rows, and tree ensembles win from 128 rows on.** The PFN is still well ahead of logistic regression and k-NN everywhere. It is still the best-calibrated model out of the prior (log-loss 0.508, against 0.527 for the random forest and 0.602 for gradient boosting).
- **The gap is in the two families with irrelevant features.** On circles and XOR, most features are pure noise and the signal is in an interaction of two of them. Tree ensembles select features by construction. In this prior, the mlp, linear and smooth families use every feature, and only the tree family ignores a few (its 7 splits use at most 7 features). So the PFN rarely saw a dataset where *most* features are noise, and it did not learn to ignore them as well as a tree does. On `make_classification`, which looks more like the prior, the PFN wins at every size.
- **This is the central property of a PFN, in both directions**: it is as good as its prior. TabPFN's much richer prior (random causal graphs, many more mechanisms, feature irrelevance) is what makes it competitive on real tables.

## 3. Ablations: ensembling, and leaving a family out of the prior

| | In-prior accuracy | Tree-family accuracy | Out-of-prior accuracy |
|---|---|---|---|
| PFN | 0.807 | 0.812 | 0.760 |
| PFN, 8-member ensemble | 0.807 | 0.813 | 0.760 |
| PFN pre-trained **without** the tree family | 0.805 | 0.803 | 0.751 |

- **Ensembling over feature and class permutations changes almost nothing** (≤ 0.003). Within this prior and this model size, the network has already learned to be nearly invariant to both. It costs 8× the inference time.
- **Leaving trees out of the prior costs surprisingly little on tree tasks** (0.812 → 0.803). On this prior's depth-3 trees, the other families already teach enough about sharp boundaries; the no-tree model was not much worse anywhere. A harder held-out family (deeper trees, real feature irrelevance) would be a sharper test.

## 4. Cost

Per table (fit + predict 256 rows): PFN 0.011 s on the GPU, whatever the training size. Random forest 0.34–0.41 s (all CPU cores). Gradient boosting 0.08–0.51 s, growing with the number of rows. Logistic regression and k-NN under 0.01 s. The PFN's cost is all in the one-off 30-minute pre-training. But its attention is quadratic in the number of rows, so this design is for small tables: it was pre-trained on at most 512 training rows and is not expected to extrapolate beyond that.

## Honest caveats

- **Baselines use scikit-learn defaults, not tuned per table.** This matters most for gradient boosting below about 40 rows, where `min_samples_leaf = 20` prevents any split (the starred numbers). Tuned trees would also gain a little at larger sizes. The PFN is untuned too, but its prior is, in effect, its tuning.
- **The in-prior comparison favours the PFN by construction.** It is the right test of whether pre-training worked (it did), not a claim about real data. The out-of-prior families are still synthetic. No real-world tables were used.
- **Small scale.** At most 10 features, 4 classes and 512 training rows; 3.2 M parameters and 30 minutes of pre-training. TabPFN v2 was pre-trained far longer on a much richer prior and handles up to 10,000 rows and 500 features.
- **One pre-training seed.** Differences of about 0.01 in accuracy between the PFN variants are within what a second pre-training run could change.

## Usage

```bash
pip install -e ".[dev]"
pytest -q                                          # 5 tests on CPU
pfnlab benchmark --quick                           # smoke run with a tiny PFN (its numbers are meaningless)
pfnlab benchmark --out docs                        # the run behind this README (~80 min on a laptop GPU)
```

```python
from pfnlab.train import device_default, pretrain, predict_proba
model, info = pretrain(device_default(), steps=20000)
proba = predict_proba(model, X_train, y_train, X_test, n_classes=3)        # one forward pass, no fitting
proba = predict_proba(model, X_train, y_train, X_test, n_classes=3, ensemble=8)
```

## Layout

```
src/pfnlab/
  priors.py       GPU-vectorised prior: mlp, linear, tree and smooth dataset families
  model.py        the PFN transformer: train rows attend to each other, test rows only to train rows
  train.py        pre-training on the prior, and predict_proba for a single table (optionally ensembled)
  experiments.py  task families in and out of the prior, scikit-learn baselines, scoring
  cli.py          `pfnlab benchmark` and the figure
tests/test_pfnlab.py
```

## References

- Müller, Hollmann, Pineda Arango, Grabocka, Hutter. *Transformers Can Do Bayesian Inference*, ICLR 2022.
- Hollmann, Müller, Eggensperger, Hutter. *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second*, ICLR 2023.
- Hollmann et al. *Accurate predictions on small data with a tabular foundation model*, Nature 2025.
- Grinsztajn, Oyallon, Varoquaux. *Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS 2022.
