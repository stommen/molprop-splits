"""Tests for the three splits. These are the part of the code that would be
easiest to get silently wrong, so they get the most tests: a leaky split does
not crash, it just reports a flattering number."""

from __future__ import annotations

import numpy as np
import pytest

from molprop import features, splits

# A small, hand-picked set: three benzamides on one scaffold, three
# unsubstituted alkanes with no scaffold at all, two pyridines, one steroid.
SMILES = [
    "c1ccccc1C(=O)N",
    "Cc1ccccc1C(=O)N",
    "Clc1ccccc1C(=O)N",
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "c1ccncc1C(=O)O",
    "Cc1ccncc1C(=O)O",
    "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O",
]


def test_murcko_scaffold_strips_side_chains():
    assert splits.murcko_scaffold("Cc1ccccc1C(=O)N") == splits.murcko_scaffold(
        "Clc1ccccc1C(=O)N"
    )


def test_acyclic_molecules_have_empty_scaffold():
    assert splits.murcko_scaffold("CCCC") == ""


def test_scaffold_groups_match_expected_structure():
    groups = splits.scaffold_groups(SMILES)
    # the three benzamides share a group
    assert groups[0] == groups[1] == groups[2]
    # the three alkanes share the empty-scaffold group
    assert groups[3] == groups[4] == groups[5]
    # the two pyridines share a group, different from the benzamides
    assert groups[6] == groups[7] != groups[0]
    # the steroid is on its own
    assert len(set(groups)) == 4


def test_random_split_is_a_partition():
    train, test = splits.random_split(100, seed=0, test_fraction=0.2)
    assert len(test) == 20
    assert len(train) == 80
    assert set(train).isdisjoint(test)
    assert sorted(np.concatenate([train, test])) == list(range(100))


def test_random_split_is_reproducible_and_seed_dependent():
    a = splits.random_split(100, seed=0)[1]
    b = splits.random_split(100, seed=0)[1]
    c = splits.random_split(100, seed=1)[1]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("seed", range(5))
def test_grouped_split_never_splits_a_group(seed):
    groups = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9])
    train, test = splits.split_by_groups(groups, seed=seed, test_fraction=0.3)
    assert set(train).isdisjoint(test)
    assert set(groups[train]).isdisjoint(groups[test])


@pytest.mark.parametrize("seed", range(5))
def test_scaffold_split_puts_no_shared_scaffold_in_both_sides(seed):
    train, test = splits.scaffold_split(SMILES, seed=seed, test_fraction=0.3)
    train_scaffolds = {splits.murcko_scaffold(SMILES[i]) for i in train}
    test_scaffolds = {splits.murcko_scaffold(SMILES[i]) for i in test}
    assert train_scaffolds.isdisjoint(test_scaffolds)


def test_cluster_split_groups_identical_fingerprints_together():
    # a molecule repeated: identical fingerprints must land in one cluster
    smiles = SMILES + ["c1ccccc1C(=O)N"]
    _, fps = features.featurise(smiles)
    groups = splits.butina_groups(fps, cutoff=0.3)
    assert groups[0] == groups[-1]


def test_cluster_split_is_a_partition():
    _, fps = features.featurise(SMILES)
    train, test = splits.cluster_split(fps, seed=0, test_fraction=0.3)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == len(SMILES)


def test_test_fraction_is_approximately_respected():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 80, size=600)
    for seed in range(5):
        _, test = splits.split_by_groups(groups, seed=seed, test_fraction=0.2)
        assert 0.10 <= len(test) / 600 <= 0.30


def test_group_statistics():
    stats = splits.group_statistics(np.array([0, 0, 1, 2, 3]))
    assert stats["n_groups"] == 4
    assert stats["largest_group"] == 2
    assert stats["singletons"] == 3
