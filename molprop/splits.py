"""Three ways of splitting the same molecules into train and test.

The whole point of this project is that these three functions, and nothing
else, are what changes between the columns of the results table.

* ``random_split`` -- shuffle the rows. The easiest split, and the one that
  answers the question "how well do I predict a molecule drawn from the same
  pile as my training molecules?".
* ``scaffold_split`` -- group molecules by their Bemis-Murcko scaffold (Bemis &
  Murcko, *J. Med. Chem.* 39, 2887 (1996)): strip side chains, keep the ring
  systems and the linkers between them. Whole scaffold groups go to train or
  to test, never both. This answers "how well do I predict a molecule built on
  a core I have never trained on?".
* ``cluster_split`` -- Taylor-Butina clustering (Butina, *J. Chem. Inf. Comput.
  Sci.* 39, 747 (1999)) on Tanimoto distance between Morgan fingerprints, then
  whole clusters to train or test. Scaffolds are a chemist's notion of
  sameness and can be fooled: two molecules with different ring systems but
  nearly identical fingerprints end up in different scaffold groups and so may
  be split across train and test. The cluster split closes that hole, at the
  price of a cutoff you have to choose.

An intuition: these are the cheminformatics versions of splitting a drive-test
dataset by row, by street and by neighbourhood. Random rows let you test next
to a point you trained on; blocks force you onto streets you have never driven.

All three splits are randomised, so that five seeds give five genuinely
different train/test pairs and the standard deviation in the results table
means something. For the two grouped splits, randomisation is over the *order
of the groups*: groups are shuffled and poured into the test set until it is
full. The deterministic MoleculeNet scaffold split, which sorts groups by size
and puts the largest in train, is a single split with no spread, so it is not
used here.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

DEFAULT_TEST_FRACTION = 0.2
#: Tanimoto *distance* cutoff for the Butina cluster split. See the README:
#: deliberately coarse, so that clusters stand in for chemical series rather
#: than for near-duplicates.
BUTINA_CUTOFF = 0.65


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Bemis-Murcko scaffold as a SMILES string.

    Acyclic molecules have an empty scaffold; they are all pooled into one
    group keyed by ``""``, as DeepChem does.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol, includeChirality=include_chirality
    )


def scaffold_groups(smiles) -> np.ndarray:
    """Integer group id per molecule, one id per distinct scaffold."""
    scaffolds = [murcko_scaffold(s) for s in smiles]
    order = {}
    ids = np.empty(len(scaffolds), dtype=int)
    for i, scaffold in enumerate(scaffolds):
        ids[i] = order.setdefault(scaffold, len(order))
    return ids


def butina_groups(fingerprints, cutoff: float = BUTINA_CUTOFF) -> np.ndarray:
    """Integer cluster id per molecule from Taylor-Butina clustering.

    ``cutoff`` is a Tanimoto *distance*: two molecules can share a cluster only
    if their fingerprint similarity is at least ``1 - cutoff``.
    """
    n = len(fingerprints)
    condensed: list[float] = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fingerprints[i], fingerprints[:i])
        condensed.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(condensed, n, cutoff, isDistData=True)
    ids = np.empty(n, dtype=int)
    for cluster_id, members in enumerate(clusters):
        for index in members:
            ids[index] = cluster_id
    return ids


def split_by_groups(
    groups: np.ndarray, seed: int, test_fraction: float = DEFAULT_TEST_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle whole groups into a test set of about ``test_fraction``.

    Groups are taken in a random order and added to test until adding the next
    one would overshoot the target; it is then skipped and the next tried.
    This keeps the test fraction close to the target even when one group is
    huge, without ever splitting a group.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rng.shuffle(unique)

    n_total = len(groups)
    target = int(round(test_fraction * n_total))
    sizes = {g: int(np.sum(groups == g)) for g in unique}

    test_groups: set = set()
    n_test = 0
    for g in unique:
        if n_test >= target:
            break
        if n_test + sizes[g] <= target or n_test == 0:
            test_groups.add(g)
            n_test += sizes[g]

    is_test = np.isin(groups, list(test_groups))
    test_idx = np.flatnonzero(is_test)
    train_idx = np.flatnonzero(~is_test)
    return train_idx, test_idx


def random_split(
    n: int, seed: int, test_fraction: float = DEFAULT_TEST_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(test_fraction * n))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def scaffold_split(
    smiles, seed: int, test_fraction: float = DEFAULT_TEST_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    return split_by_groups(scaffold_groups(smiles), seed, test_fraction)


def cluster_split(
    fingerprints,
    seed: int,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    cutoff: float = BUTINA_CUTOFF,
) -> tuple[np.ndarray, np.ndarray]:
    return split_by_groups(butina_groups(fingerprints, cutoff), seed, test_fraction)


SPLIT_NAMES = ("random", "scaffold", "cluster")


def make_split(kind: str, *, n: int, smiles=None, fingerprints=None, seed: int,
               test_fraction: float = DEFAULT_TEST_FRACTION,
               groups: np.ndarray | None = None):
    """Dispatch to one of the three splits.

    ``groups`` lets the caller pass precomputed scaffold or cluster ids, which
    is what the experiment script does: the ids do not depend on the seed, so
    they are computed once per dataset and reused for all five seeds.
    """
    if kind == "random":
        return random_split(n, seed, test_fraction)
    if kind in ("scaffold", "cluster"):
        if groups is None:
            groups = (
                scaffold_groups(smiles)
                if kind == "scaffold"
                else butina_groups(fingerprints)
            )
        return split_by_groups(groups, seed, test_fraction)
    raise KeyError(f"unknown split {kind!r}; choose from {SPLIT_NAMES}")


def group_statistics(groups: np.ndarray) -> dict:
    _, counts = np.unique(groups, return_counts=True)
    return {
        "n_groups": int(len(counts)),
        "largest_group": int(counts.max()),
        "median_group_size": float(np.median(counts)),
        "singletons": int(np.sum(counts == 1)),
        "fraction_in_singletons": float(np.sum(counts == 1) / counts.sum()),
    }
