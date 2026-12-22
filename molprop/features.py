"""Molecular featurisation: Morgan fingerprints plus a handful of descriptors.

Two representations are built from the same molecules:

* **Fingerprint** -- binary Morgan (ECFP-like) fingerprint, radius 2, 2048 bits
  (Rogers & Hahn, *J. Chem. Inf. Model.* 50, 742 (2010)). Each bit says whether
  some circular substructure, up to two bonds out from an atom, is present. It
  is the cheminformatics equivalent of a bag-of-words: no geometry, no
  conformers, just "which local environments does this molecule contain".
* **Descriptors** -- eight physico-chemical numbers (molecular weight, Crippen
  logP, TPSA, rotatable bonds, H-bond donors and acceptors, ring count,
  fraction of sp3 carbons). These carry the bulk properties a fingerprint is
  bad at: a fingerprint knows a molecule has an ester, not that it weighs
  400 Da.

The models see the two blocks concatenated. The same fingerprints are reused,
unscaled and as RDKit bit vectors, for the Butina cluster split and for the
nearest-neighbour Tanimoto similarity in :mod:`molprop.applicability`, so the
split, the model and the applicability analysis all talk about the same notion
of "similar".
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

FP_RADIUS = 2
FP_BITS = 2048

DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumRotatableBonds",
    "NumHDonors",
    "NumHAcceptors",
    "RingCount",
    "FractionCSP3",
]

_DESCRIPTOR_FUNCS = {
    "MolWt": Descriptors.MolWt,
    "MolLogP": Crippen.MolLogP,
    "TPSA": rdMolDescriptors.CalcTPSA,
    "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds,
    "NumHDonors": rdMolDescriptors.CalcNumHBD,
    "NumHAcceptors": rdMolDescriptors.CalcNumHBA,
    "RingCount": rdMolDescriptors.CalcNumRings,
    "FractionCSP3": rdMolDescriptors.CalcFractionCSP3,
}


def _generator():
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_BITS
    )


def mols_from_smiles(smiles) -> list[Chem.Mol]:
    mols = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit could not parse {smi!r}")
        mols.append(mol)
    return mols


def fingerprint_bitvects(mols) -> list:
    """RDKit ExplicitBitVect fingerprints, for Tanimoto similarity."""
    gen = _generator()
    return [gen.GetFingerprint(mol) for mol in mols]


def fingerprint_matrix(mols) -> np.ndarray:
    """Dense (n_molecules, FP_BITS) uint8 fingerprint matrix, for the models."""
    gen = _generator()
    out = np.zeros((len(mols), FP_BITS), dtype=np.uint8)
    for i, mol in enumerate(mols):
        for bit in gen.GetFingerprint(mol).GetOnBits():
            out[i, bit] = 1
    return out


def descriptor_matrix(mols) -> np.ndarray:
    """Dense (n_molecules, 8) float descriptor matrix."""
    out = np.empty((len(mols), len(DESCRIPTOR_NAMES)), dtype=float)
    for i, mol in enumerate(mols):
        for j, name in enumerate(DESCRIPTOR_NAMES):
            out[i, j] = _DESCRIPTOR_FUNCS[name](mol)
    return out


def featurise(smiles):
    """Return ``(X, fingerprints)`` for a sequence of SMILES.

    ``X`` is the model input: fingerprint bits followed by the descriptors.
    ``fingerprints`` are the RDKit bit vectors, for similarity work.
    """
    mols = mols_from_smiles(smiles)
    fp = fingerprint_matrix(mols)
    desc = descriptor_matrix(mols)
    X = np.hstack([fp.astype(float), desc])
    return X, fingerprint_bitvects(mols)


def feature_names() -> list[str]:
    return [f"fp_{i}" for i in range(FP_BITS)] + list(DESCRIPTOR_NAMES)
