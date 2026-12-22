# Private walkthrough — do not publish

This file is for you, not for a recruiter. Delete it before the repo goes
public (`git apply remove-walkthrough.patch`, or just `git rm`). It exists
because of the ground rule in the project briefs: **you must be able to explain
every line.** Work through it until you could rebuild the repository alone,
then throw it away.

---

## 1. The one-sentence version

Four regressors × three ways of splitting the same molecules × five seeds, on
two MoleculeNet regression sets. The split is the independent variable. The
finding is that the penalty for a harder split is large (up to +67 % RMSE) and
**dataset-dependent in a way that reverses the usual advice**: on ESOL the
scaffold split is the harder one, on Lipophilicity the cluster split is.

If you remember nothing else, remember the three numbers in the abstract:
gradient boosting goes 0.624 → 0.884 → 0.678 on ESOL (random → scaffold →
cluster) and 0.671 → 0.723 → 0.814 on Lipophilicity.

---

## 2. The chemistry you need, in physicist's terms

You are an engineering physicist; none of this is deep, but the vocabulary is
unfamiliar, and an AZ interviewer will notice if you fumble it.

**SMILES** is a string encoding of a molecular graph. `CCO` is ethanol:
carbon–carbon–oxygen, hydrogens implied. Lower case means aromatic:
`c1ccccc1` is benzene. The same molecule has many valid SMILES, which is why
`molprop/data.py` canonicalises every string through RDKit before doing
anything else — otherwise the same molecule appears twice under two names and
your "duplicate removal" misses it.

**Morgan / ECFP fingerprint.** Take each atom. Look at its neighbourhood out to
radius 1, then radius 2 (two bonds). Hash each of those local environments to
an integer, and set that bit in a 2048-bit vector. The result is a
bag-of-substructures. The physics analogy that works: it is a **structure
factor** — you have thrown away the positions and kept a list of which local
motifs occur. Two consequences you should be able to state:

1. It is *lossy and collides*. 2048 bits cannot encode every possible
   substructure, so two different molecules can have identical fingerprints.
   The repo actually hits this: some ESOL test molecules have Tanimoto 1.0 to a
   training molecule and are still a different compound.
2. It has **no notion of quantity or size** beyond which bits are set. That is
   why the eight descriptors are concatenated: molecular weight, logP, TPSA
   and so on carry the bulk properties the fingerprint is blind to.

**Tanimoto similarity** between two bit vectors is `|A∩B| / |A∪B|` — the
Jaccard index. 1.0 = identical bit patterns, 0.0 = no shared substructure. For
ECFP4, "0.4 is a weak match, 0.7 is a close analogue" is the usual rule of
thumb; don't quote it as a law.

**Bemis–Murcko scaffold.** Delete all side chains; keep the ring systems and
the linkers joining them. Aspirin's scaffold is just benzene. A molecule with
no rings has an *empty* scaffold — and all such molecules get pooled into one
group, which matters enormously for ESOL (316 of 1117 molecules, 28 %, are
acyclic). Know this number; it is the explanation for finding 3 in the README.

**Taylor–Butina clustering** is a single-pass "leader" clustering: compute all
pairwise distances, sort molecules by how many neighbours they have within the
cutoff, take the most connected as a cluster centroid, assign its unassigned
neighbours to it, repeat. It is O(N²) in memory for the distance matrix, which
is why it is fine at 4200 molecules and would not be at 10⁶.

**ESOL** is aqueous solubility, log₁₀ of mol/L. Negative numbers: −5 means
10⁻⁵ mol/L, very insoluble. **Lipophilicity** is logD at pH 7.4 — the
octanol/water partition coefficient of a compound at physiological pH,
including its ionised forms (that is what distinguishes logD from logP).
Both are "will this drug get where it needs to go" properties.

---

## 3. File by file, and the decision inside each

### `molprop/data.py`

The only non-obvious thing here is `clean_frame`. Two points to be able to
defend:

- **Canonicalise before de-duplicating.** If you de-duplicate on the raw
  strings you miss `C(C)O` vs `CCO`.
- **Average duplicates rather than dropping them.** ESOL has 11 molecules
  measured twice, disagreeing by up to 1.03 log units. That disagreement is a
  rough floor on achievable RMSE and is worth quoting: your best model's 0.62
  is not far above the dataset's own noise. If a duplicate pair were split
  across train and test, you would be scoring the model on a molecule it has
  memorised.

Lipophilicity has zero duplicates, which tells you MoleculeNet already
de-duplicated that one.

### `molprop/features.py`

`rdFingerprintGenerator.GetMorganGenerator` is the modern API; the old
`AllChem.GetMorganFingerprintAsBitVect` is deprecated. The fingerprints are
computed **once** and reused for the models, the cluster split and the
similarity analysis. Be ready to say why that matters: if the split used one
notion of similarity and the applicability analysis another, the claim "the
cluster split moves the test set to 0.40 mean similarity" would be comparing
apples to oranges.

Why 2048 bits and radius 2? Because it is the field's default, and because the
project is not about the representation. If pushed: radius 3 (ECFP6) and
count-based rather than binary fingerprints would be the obvious next knobs.

### `molprop/splits.py` — the heart of it

Read this file twice. Everything else is scaffolding.

`split_by_groups` is the one piece of real logic. It shuffles the groups,
then pours them into the test set, **skipping** any group that would overshoot
the 20 % target rather than truncating it. The `or n_test == 0` clause is the
edge case: if the very first group drawn is already larger than the target
(ESOL's 316-molecule empty-scaffold group is), it still goes in, so the test
fraction can overshoot on that seed. That is deliberate — the alternative is
that the biggest, most interesting group can never be tested on. Be ready to
say that, and to say the alternative design (sort groups by size, largest to
train, as DeepChem does) gives exactly one split and therefore no error bars,
which is the habit this project is trying to break.

The randomisation-over-group-order design is *why* you can report mean ± sd at
all. In the three-body project you had two seeds and the spreads were a rough
guide; here five seeds over genuinely different splits is the point.

### `molprop/models.py`

The thing to defend: **nothing is tuned per split.** If you tuned the random
forest separately on each split, a harder split would differ both in difficulty
*and* in how much search you had spent, and the comparison would be
meaningless. Ridge's alpha is the single exception, chosen by leave-one-out CV
inside the training fold — note that `RidgeCV` with `cv=None` does LOO in
closed form from one SVD, which is why it costs 5 seconds and not 5 minutes.

The train-mean baseline is not decoration. It is how you separate "the model
transfers worse" from "the test set is intrinsically more variable". On the
ESOL scaffold split the baseline itself gets 13 % worse, so part of that
split's penalty is distributional, not generalisation failure. This is the
single most sophisticated point in the project; make sure you can say it
cleanly.

### `molprop/applicability.py`

Nearest-neighbour Tanimoto, binned. One subtlety that was a real bug: the
top bin's upper edge is `np.inf`, not `1.0`. With `right=False` and an edge at
exactly 1.0, every test molecule with similarity exactly 1.0 fell outside all
bins and was silently dropped — 65 ESOL molecules, the most similar ones, i.e.
precisely the ones that would have pulled the top bin's RMSE down. The test
`test_similarity_of_exactly_one_lands_in_the_top_bin` locks it. Mention this if
asked "what went wrong"; a silently-dropped-rows bug in a binning routine is
exactly the kind of thing interviewers like to hear you caught.

### `molprop/evaluate.py`, `scripts/`

Mechanical. The one design point: `precompute` computes the scaffold ids and
the Butina clusters once per dataset, because they do not depend on the seed.
The Butina clustering of 4200 molecules is the slowest single operation in the
project.

---

## 4. The results, and how to talk about them

### The table you should be able to redraw on a whiteboard

```
                      random   scaffold   cluster
ESOL  gradient boost   0.62      0.88       0.68     (log mol/L)
Lipo  gradient boost   0.67      0.72       0.81     (log units)
```

### The three findings, in the order you should give them

1. **Model ranking is robust, model *performance* is not.** Gradient boosting
   wins all six combinations; ridge loses all six. So if the question is "which
   model", any split answers it. If the question is "how good is it", the split
   is most of the answer. This is a genuinely useful thing to tell a project
   team and it is not the usual framing.

2. **Scaffold splitting is nearly free on Lipophilicity.** Mean
   nearest-neighbour similarity: 0.647 random → 0.566 scaffold → 0.404 cluster.
   44 % of Lipophilicity molecules are the only member of their scaffold group,
   so removing a scaffold removes almost nothing: the near-analogue with a
   different ring system is still in training. Reimer, Do & Green (2026) report
   the same for this dataset. You arrived at it independently, which is the
   right way round.

3. **ESOL's scaffold split is hard for a reason that is not distance.**
   Scaffold and cluster splits land at the same mean similarity (0.434 vs
   0.433) but 0.88 vs 0.68 RMSE. The scaffold groups are chemically coherent
   *classes*, so removing one shifts the target distribution. Evidence: the
   train-mean baseline also degrades. Caveat you must give: n = 5 seeds, that
   baseline shift has p = 0.22, so it is a supported hypothesis, not a result.

### The applicability curve

0.95 → 0.59 log units on ESOL, 0.98 → 0.48 on Lipophilicity as
nearest-neighbour similarity rises. This is the deliverable a medicinal chemist
would actually use. The honest caveats: it flattens on ESOL above 0.5
similarity, the top bins are small, and there is a positive bias at low
similarity (+0.11 log units) because the model shrinks towards the training
mean when it has nothing to go on. That shrinkage is worth naming — it means
the model is not only wrong far from home, it is *optimistic*, which is the
dangerous direction for a solubility prediction.

### What you did *not* do, and why

- No graph neural network. The brief said skip it; the honest defence is that
  at n ≈ 10³ the literature does not show GNNs reliably beating descriptor
  models, and it would have added days to a project whose subject is the split.
- No multi-task learning, no pretrained chemical language model, no conformal
  prediction. Conformal prediction is the obvious next step and you should
  say so when asked how to make it production-grade.
- No hyperparameter search. Deliberate; see above.

---

## 5. Answers to the interview questions in the brief

Rehearse these aloud. Do not memorise them word for word; the point is to own
the reasoning.

**"What is a scaffold split, and why is it the default here?"**
Group molecules by their Bemis–Murcko framework — ring systems plus linkers,
side chains stripped — and put whole groups on one side. It is the default
because medicinal chemistry works in *series*: you find a hit, then make fifty
analogues of it. A random split tests you on analogue 51 of a series you have
already seen, which is not the question the project team is asking. The
scaffold split is also cheap, deterministic and interpretable, which is most of
why it won. My result is that it is a *weak* default: on Lipophilicity it is
barely harder than random.

**"Your random-split number looks better. Which one goes in a slide deck for a
project team, and why?"**
Neither alone. I would put the cluster-split number as the headline with the
random number beside it labelled as the ceiling, and the error-vs-similarity
curve as the thing the team uses. The reason is that the single number answers
"how well does this do on a molecule drawn from the same pile", and nobody is
drawing from the pile — they have a specific molecule, and what they need to
know is how far it is from anything we have measured. If forced to one number,
the cluster-split one, because it is the only one of the three that measured
what it claimed to on both datasets.

**"If solubility and lipophilicity degrade differently, why might that be?"**
Three candidate reasons, and I can only distinguish the first two with my data.
(a) *Dataset structure*: Lipophilicity has 2408 scaffolds for 4200 molecules
and 44 % singletons, so a scaffold split hardly separates anything; ESOL has
269 scaffolds for 1117 molecules with one group holding 28 %, so a scaffold
split removes big coherent chunks. (b) *Size*: 4200 vs 1117 — more data means
the model is less dependent on any one neighbourhood, so Lipophilicity degrades
less under scaffold splitting but has more room for a cluster split to hurt.
(c) *Physics*, which I did not test: solubility is dominated by the crystal
lattice and by whether the molecule can hydrogen-bond, so it is strongly
scaffold-driven; logD is closer to an additive, fragment-based property, so a
model can extrapolate to a new ring system by summing contributions it already
knows. If I had another week I would test (c) by checking whether a purely
additive descriptor model (Crippen logP alone) degrades less under scaffold
splitting on Lipophilicity than on ESOL.

**"A chemist brings you a molecule unlike anything in training. What does the
model say, and what do you say?"**
The model says something — that is the problem. What I say is: compute the
Tanimoto to the nearest training compound. If it is below 0.3, my measured
RMSE in that regime is about 0.95–0.98 log units, which on solubility is a
factor of ten, and the predictions are biased about +0.1 towards the mean, so
the model will tend to tell you the compound is *more* soluble than it is. At
that point the prediction is worth using to rank a list, not to decide whether
to run an experiment. And I would say what would fix it: measure five
compounds in that region and retrain, which is far cheaper than a better model.

**"How would this become something a medicinal chemist uses weekly?"**
Four things, in order of value per unit of work. (1) Ship the applicability
number with every prediction, not just the point estimate — a traffic light
driven by nearest-neighbour similarity. (2) Replace the bin averages with
conformal prediction so each molecule gets a calibrated interval rather than a
bin average. (3) Retrain on a schedule as the project's own assay data arrives,
and track whether new compounds are landing inside or outside the domain —
that is the early warning that the series has moved. (4) Only then worry about
a better model. The ordering is the point: the model is the cheapest part.

**Questions they will ask that the brief did not list:**

- *"Why RMSE and not R²?"* RMSE is in the units the chemist thinks in. R² is in
  the table too, and it tells a different story: it uses the test set's own
  variance, so it partly cancels the distributional shift that inflates ESOL's
  scaffold RMSE. Worth having both.
- *"Five seeds is not many."* Agreed. It is enough to show the scaffold/cluster
  effects are not noise for the three real models (Welch p < 0.05 for eleven of
  twelve comparisons), and not enough for the baseline-shift claim.
- *"How do you know you have no leakage?"* `test_no_test_molecule_appears_in_
  its_own_training_set` re-derives the training SMILES and asserts the
  intersection with the test SMILES is empty, for all three splits; the grouped
  splits additionally assert no scaffold or cluster appears on both sides. And
  duplicates are collapsed before splitting, which is the leak that unit tests
  usually miss.

---

## 6. CV lines — only once you have pushed it and re-read it

Quantitative row: add *molecular property prediction / cheminformatics*.
Programming row: add *RDKit*.

Project line:
> **Honest splits for molecular property prediction** (2026). Compared random,
> Bemis–Murcko scaffold and Butina cluster splits on ESOL and Lipophilicity
> (MoleculeNet) across four regressors and five seeds: scaffold splitting costs
> +42 % RMSE on ESOL but only +8 % on Lipophilicity, and built a
> domain-of-applicability curve (error vs nearest-neighbour Tanimoto) that
> varies by a factor of two. github.com/stommen/molprop-splits

Sentence for the AZ letter (one, not two):
> Comparing random, scaffold and cluster splits on two MoleculeNet sets, I
> found that the usual scaffold split is nearly as optimistic as a random one
> on lipophilicity while costing 42 % more error on solubility — so I would
> deploy the model with a nearest-neighbour applicability check attached,
> rather than trusting a single benchmark number.

**Do not** claim anything about virtual screening, about GNNs, or about
proprietary data. You tested two small public regression sets.

---

## 7. Before you publish

- [ ] Read every file top to bottom. If a line is unclear, change it until it
      is yours.
- [ ] Re-run `./reproduce.sh` on your own machine and check the numbers in the
      README against the regenerated `results/tables.md`.
- [ ] Check `data/raw/README.md`'s licence claim yourself against the DeepChem
      repository before the repo goes public.
- [ ] `git apply remove-walkthrough.patch`, or `git rm WALKTHROUGH_private.md`,
      and amend the history so this file was never pushed.
- [ ] Turn on GitHub Actions and confirm the badge goes green.
