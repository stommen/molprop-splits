# Honest splits for molecular property prediction

![tests](https://github.com/stommen/molprop-splits/actions/workflows/tests.yml/badge.svg)

**Summary.** How much of a model's apparent skill at predicting a molecular
property survives a harder train/test split? I predict aqueous solubility
(ESOL, 1117 molecules) and lipophilicity (logD at pH 7.4, 4200 molecules) from
RDKit Morgan fingerprints plus eight descriptors, and fit the same four
regressors — a train-mean baseline, ridge, a random forest and gradient
boosting — under three splits: **random**, **Bemis–Murcko scaffold** and a
**Butina fingerprint-cluster** split, five seeds each. That is 120 fits, and
the only thing that changes between columns of the results table is the split.

The headline is that **the penalty for a harder split is large, and the two
datasets disagree about which split is harder.** For gradient boosting, going
from a random to a scaffold split costs **+42 % RMSE on ESOL** but only
**+8 % on Lipophilicity**; going to a cluster split costs **+9 % on ESOL** and
**+21 % on Lipophilicity**. So a scaffold split, the field's default, is close
to a random split on Lipophilicity, and a cluster split is close to a random
split on ESOL. Reporting one number from one split tells a project team almost
nothing about how the model will behave on their next compound.

What does generalise is the **domain of applicability**: pooled over all
splits, gradient-boosting RMSE falls monotonically with how similar a test
molecule is to its nearest training molecule — from 0.95 to 0.59 log units on
ESOL and from 0.98 to 0.48 on Lipophilicity. That curve, not the single
headline RMSE, is what tells you whether to believe a prediction.

This is the cheminformatics version of the spatial-block cross-validation in my
[radio signal-strength pipeline](https://github.com/stommen/radio-signal-pipeline):
same question, different domain. Rows next to each other in a drive test, like
molecules on the same scaffold, are not independent, and a split that ignores
that reports an error roughly half the real one.

## Results

Test fraction 0.2, five seeds (0–4), mean ± standard deviation over seeds. The
split groups (scaffolds, clusters) are fixed per dataset; the seed shuffles
which whole groups go to test, so every seed is a genuinely different split.

### ESOL solubility (n = 1117) — RMSE in log mol/L

| Model | random | scaffold | cluster | scaffold vs random | cluster vs random |
|---|---|---|---|---|---|
| Train-mean baseline | 2.123 ± 0.103 | 2.395 ± 0.416 | 2.018 ± 0.192 | +13 % | −5 % |
| Ridge regression | 1.023 ± 0.041 | 1.410 ± 0.085 | 1.208 ± 0.092 | +38 % | +18 % |
| Random forest | 0.781 ± 0.085 | 1.304 ± 0.181 | 1.001 ± 0.142 | +67 % | +28 % |
| **Gradient boosting** | **0.624 ± 0.044** | **0.884 ± 0.095** | **0.678 ± 0.026** | **+42 %** | **+9 %** |

### Lipophilicity logD at pH 7.4 (n = 4200) — RMSE in log units

| Model | random | scaffold | cluster | scaffold vs random | cluster vs random |
|---|---|---|---|---|---|
| Train-mean baseline | 1.205 ± 0.031 | 1.193 ± 0.065 | 1.213 ± 0.069 | −1 % | +1 % |
| Ridge regression | 0.808 ± 0.036 | 0.861 ± 0.033 | 0.980 ± 0.020 | +7 % | +21 % |
| Random forest | 0.770 ± 0.022 | 0.833 ± 0.051 | 0.930 ± 0.037 | +8 % | +21 % |
| **Gradient boosting** | **0.671 ± 0.031** | **0.723 ± 0.031** | **0.814 ± 0.037** | **+8 %** | **+21 %** |

![RMSE by model and split](results/figures/fig_rmse_by_split.png)

For the three real models, every increase above is significant at p < 0.05 by a
Welch t-test over the five seeds, except ESOL gradient boosting on the cluster
split (p = 0.051). None of the shifts in the train-mean baseline row reach
significance with five seeds. All sixteen tests are in
[`results/significance.csv`](results/significance.csv), and the full numbers,
R² for every cell and the split statistics are in
[`results/tables.md`](results/tables.md); one row per fit is in
[`results/runs.csv`](results/runs.csv).

### Three things worth saying out loud

**1. The model ranking is stable; the numbers are not.** Gradient boosting wins
all six dataset × split combinations, and the random forest beats ridge in all
six. If you only want to know *which* model to use, any split will do. If you
want to know *how well it will work*, the split is most of the answer.

**2. On Lipophilicity, a scaffold split is barely harder than a random one.**
The reason is visible in one number. The mean Tanimoto similarity from a test
molecule to its nearest training molecule is 0.647 under a random split and
only drops to 0.566 under a scaffold split — but to 0.404 under the cluster
split. Lipophilicity has 2408 distinct scaffolds for 4200 molecules, and 44 %
of molecules sit in a scaffold group of one, so removing a scaffold removes
almost nothing: a near-identical analogue with a different ring system stays in
training. This matches the finding of Reimer, Do & Green (2026) that scaffold
and UMAP splits on Lipophilicity are statistically indistinguishable from
random.

**3. On ESOL the scaffold split is harder than the cluster split even at the
same distance.** Scaffold and cluster splits put the test set at almost
identical mean similarity (0.434 vs 0.433), yet gradient boosting scores 0.884
on the scaffold split and 0.678 on the cluster split. So distance is not the
whole story: ESOL's scaffold groups are chemically coherent classes (the single
largest "scaffold" is the empty one, 316 acyclic molecules, 28 % of the set),
and removing one removes a whole region of the *target* distribution, not just
of the feature space. The train-mean baseline degrades by 13 % on the ESOL
scaffold split, against −5 % on the cluster split. Part of the scaffold penalty
is therefore that the test set itself is more variable, not that the model
transfers worse — though with five seeds that baseline shift is not itself
significant (p = 0.22), so treat it as a hypothesis the figure supports rather
than a measured effect.

### Domain of applicability: when should you believe the model?

For each test molecule I take the Tanimoto similarity to its **nearest**
training molecule, on the same fingerprints the model sees, and bin the test
set by it. Rows from all three splits and all five seeds are pooled, so this is
one curve over 3345 (ESOL) and 12 600 (Lipophilicity) test predictions.

| Similarity to nearest training molecule | ESOL: molecules | ESOL: RMSE | Lipo: molecules | Lipo: RMSE |
|---|---|---|---|---|
| < 0.3 | 567 | 0.946 | 1536 | 0.975 |
| 0.3 – 0.4 | 714 | 0.831 | 2759 | 0.834 |
| 0.4 – 0.5 | 616 | 0.729 | 1691 | 0.797 |
| 0.5 – 0.6 | 640 | 0.574 | 1440 | 0.711 |
| 0.6 – 0.8 | 601 | 0.603 | 3716 | 0.604 |
| > 0.8 | 207 | 0.588 | 1458 | 0.483 |

![error against nearest-neighbour similarity](results/figures/fig_error_vs_similarity.png)

The curve is monotone on Lipophilicity (a factor of 2.0 from the least to the
most similar bin) and monotone on ESOL down to similarity 0.5, after which it
flattens at about 0.6 log units. **A single number hides a factor of two.** A
chemist who brings a molecule with no close analogue in the training set should
be told 0.95 log units, not the headline 0.67; one working inside a known
series can be told 0.5.

Two honest caveats on this curve. The bias column in
[`results/tables.md`](results/tables.md) shows the model is also slightly
*optimistic* about dissimilar molecules (predictions sit +0.11 log units above
truth on ESOL below similarity 0.3), i.e. it shrinks towards the training mean.
And a Tanimoto of exactly 1.0 does not mean the same molecule: a 2048-bit
Morgan fingerprint collides, and ESOL contains distinct compounds with
identical fingerprints. 207 of the ESOL test predictions sit above 0.8
similarity, and those bins are the noisiest in the table.

### How much does the cluster split's cutoff matter?

A cluster split has a free parameter the scaffold split does not: the Butina
distance cutoff. A cutoff too tight gives mostly singleton clusters and the
split collapses towards random. I swept it.

![cutoff sensitivity](results/figures/fig_cutoff_sensitivity.png)

| Butina cutoff | ESOL RMSE | ESOL clusters | Lipo RMSE | Lipo clusters |
|---|---|---|---|---|
| 0.40 | 0.679 ± 0.040 | 794 | 0.753 ± 0.047 | 2067 |
| 0.50 | 0.709 ± 0.060 | 580 | 0.789 ± 0.034 | 1653 |
| 0.60 | 0.681 ± 0.068 | 423 | 0.814 ± 0.014 | 1265 |
| **0.65** (used above) | **0.678 ± 0.026** | **346** | **0.814 ± 0.037** | **1081** |
| 0.70 | 0.673 ± 0.028 | 252 | 0.864 ± 0.055 | 821 |

Lipophilicity responds to the cutoff as you would hope: coarser clusters, lower
test-set similarity, higher error. **ESOL does not respond at all** — flat
within the seed spread across the whole range. With 1117 molecules there is not
enough chemistry for a fingerprint-cluster split to bite, and the scaffold
split is the harder test on this dataset. That is a real result, and it is the
opposite of what the virtual-screening literature (Guo et al., 2024) finds on
much larger screening sets.

## Which split would I trust before a wet-lab experiment?

**The cluster split, and I would quote the applicability curve rather than any
single RMSE.** The reason is what the number is *for*. A project team asking
whether to synthesise and test a compound is not sampling from the dataset;
they are asking about a molecule they have, and the honest question is how far
that molecule sits from anything the model has seen. The random split answers a
question nobody asked, because its test molecules sit at 0.65 mean similarity
to training — it measures interpolation inside a series. The scaffold split is
the field's default and it is *cheap* and interpretable, but as Lipophilicity
shows here, it can be nearly as optimistic as random when a dataset has many
small scaffold groups, and it can be pessimistic for a reason unrelated to
distance when it removes a whole chemical class, as in ESOL. The cluster split
measures what it claims to measure in both datasets, at the cost of a cutoff
you have to defend.

In practice I would report the cluster-split number as the headline, the random
number beside it as the ceiling, and the error-vs-similarity curve as the thing
the team actually uses: *this model is worth 0.5 log units inside a known
series and 1.0 outside it, so use it to rank analogues, not to decide whether a
novel scaffold is soluble.*

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                  # 35 unit tests, ~1 min
./reproduce.sh                       # everything below, ~25 min on 4 CPU cores

python scripts/run_experiments.py    # 120 fits + the cutoff sweep -> results/*.csv
python scripts/make_figures.py       # figures + results/tables.md, seconds
```

No GPU, no network and no DeepChem install: the two raw CSVs are committed
under `data/raw/` (see [`data/raw/README.md`](data/raw/README.md) for their
provenance and licence), and `python scripts/download_data.py` refetches them
from the original URLs if you want to check them. Everything is seeded; the
committed `results/` were produced by exactly these commands on Python 3.13 in
22.9 minutes.

## Repository layout

```
molprop/data.py            loading, SMILES canonicalisation, duplicate handling
molprop/features.py        Morgan fingerprints (r=2, 2048 bits) + 8 descriptors
molprop/splits.py          random / Bemis-Murcko scaffold / Butina cluster
molprop/models.py          mean, ridge, random forest, gradient boosting
molprop/applicability.py   nearest-neighbour Tanimoto, error-vs-similarity bins
molprop/evaluate.py        the models x splits x seeds loop, metrics, summaries
scripts/                   download, run, figures
tests/                     35 unit tests, including a leakage test per split
results/                   every CSV and figure in this README
```

## Method in brief

- **Cleaning.** SMILES are canonicalised with RDKit and duplicate molecules are
  collapsed to their mean target *before* splitting; otherwise one copy can land
  in train and the other in test and flatter every split. ESOL has 11 such
  duplicates, disagreeing by up to 1.03 log units, which is itself a useful
  floor on how well any model could do. Lipophilicity has none.
- **Features.** Binary Morgan fingerprint, radius 2, 2048 bits, concatenated
  with molecular weight, Crippen logP, TPSA, rotatable bonds, H-bond donors and
  acceptors, ring count and fraction of sp³ carbons. The same fingerprints are
  reused for the cluster split and for the similarity analysis, so "similar"
  means one thing throughout.
- **Models.** Nothing is tuned per split, which would confound difficulty with
  search effort. Ridge picks its alpha by leave-one-out CV inside the training
  set only. The random forest is 500 trees with `max_features="sqrt"`; gradient
  boosting is scikit-learn's `HistGradientBoostingRegressor`, 500 iterations,
  learning rate 0.05, early stopping on an internal 15 % validation split.
- **Splits.** All three are randomised over seeds. For the grouped splits the
  randomisation is over the order of the groups: groups are shuffled and poured
  into the test set until it reaches 20 %. The deterministic MoleculeNet
  scaffold split, which sorts groups by size and puts the largest in train, is a
  single split with no spread, so it is not used.
- **No graph neural network.** With 1117 and 4200 molecules the literature
  consistently finds descriptor models competitive with GNNs, and a GNN would
  add days and a tuning budget to a project whose subject is the split.

## Limitations

- Five seeds. The standard deviations are over five randomised splits of one
  dataset, not over five datasets; they say how much the split choice wobbles,
  not how the result would transfer to another assay.
- The Butina cutoff is a choice. 0.65 was fixed for both datasets and the sweep
  above shows what the choice buys; on ESOL it buys nothing.
- Two datasets, both regression, both small, both from MoleculeNet, which is
  itself a curated and somewhat easy benchmark. Nothing here is evidence about
  how splits behave on a proprietary assay with hundreds of thousands of rows.
- The nearest-neighbour Tanimoto is the simplest possible applicability
  measure. Conformal prediction or an ensemble-variance interval would give a
  calibrated per-molecule interval rather than a bin average.
- `measured log solubility` in ESOL is pooled from several original sources;
  its own experimental error is not negligible and is not modelled here.

## Credits and references

**Data**

- Z. Wu, B. Ramsundar, E. N. Feinberg, J. Gomes, C. Geniesse, A. S. Pappu,
  K. Leswing, V. Pande, "MoleculeNet: a benchmark for molecular machine
  learning", *Chem. Sci.* 9, 513 (2018),
  [arXiv:1703.00564](https://arxiv.org/abs/1703.00564). Both datasets are
  distributed with DeepChem under the MIT licence.
- J. S. Delaney, "ESOL: estimating aqueous solubility directly from molecular
  structure", *J. Chem. Inf. Comput. Sci.* 44, 1000 (2004).
- The Lipophilicity set is curated from ChEMBL
  ([chembl.org](https://www.ebi.ac.uk/chembl/)).

**Methods**

- G. W. Bemis, M. A. Murcko, "The properties of known drugs. 1. Molecular
  frameworks", *J. Med. Chem.* 39, 2887 (1996) — the scaffold definition.
- D. Butina, "Unsupervised data base clustering based on Daylight's fingerprint
  and Tanimoto similarity: a fast and automated way to cluster small and large
  data sets", *J. Chem. Inf. Comput. Sci.* 39, 747 (1999) — the cluster split.
- D. Rogers, M. Hahn, "Extended-connectivity fingerprints", *J. Chem. Inf.
  Model.* 50, 742 (2010) — the fingerprint.

**On splits**

- Q. Guo, S. Hernandez-Hernandez, P. J. Ballester, "Scaffold splits overestimate
  virtual screening performance",
  [arXiv:2406.00873](https://arxiv.org/abs/2406.00873) (2024). Note this is
  about *virtual screening* on 60 NCI-60 activity datasets, not about solubility
  or logD; it motivated the cluster split used here but its conclusion does not
  transfer automatically, and on ESOL I find the opposite.
- B. M. Reimer, V. Do, A. G. Green, "Chemical space separation: scaffold and
  UMAP splits are closer to random than we think", ChemRxiv preprint (August
  2026), [sage.cs.umass.edu](https://sage.cs.umass.edu/publication/reimer_chemspace/).
  Not peer reviewed. Reports that on Lipophilicity (among others) scaffold and
  UMAP splits do not differ significantly from random, which is what I see here.
- L. Brinkmann, R. Kretzschmar, J. A. Emmert, G. Prastalo, A. Dalla Tomba,
  F. Kretschmer, S. Böcker, "Reliable evaluation for small molecule machine
  learning", [arXiv:2612.01328](https://arxiv.org/abs/2612.01328) (December
  2026). Proposes a maximum-common-edge-subgraph split and reports a similar
  drop when splits are made to match the intended application domain.

**Software**

- RDKit ([rdkit.org](https://www.rdkit.org/)), scikit-learn, NumPy, pandas,
  Matplotlib, SciPy. Exact versions in [`requirements.txt`](requirements.txt).

MIT licence, see [LICENSE](LICENSE).
