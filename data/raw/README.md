# Raw data

Both files come from MoleculeNet (Wu et al., *Chem. Sci.* 9, 513 (2018),
arXiv:1703.00564) and are distributed with DeepChem under the **MIT licence**.
They are committed here, unmodified, so that the whole project runs offline;
`python scripts/download_data.py` refetches them from the original URLs.

| File | Source | Rows | Target column |
|---|---|---|---|
| `delaney-processed.csv` | <https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv> | 1128 | `measured log solubility in mols per litre` |
| `Lipophilicity.csv` | <https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv> | 4200 | `exp` |

`delaney-processed.csv` is the ESOL set of Delaney, *J. Chem. Inf. Comput.
Sci.* 44, 1000 (2004): measured aqueous solubility in log mol/L. Note that the
file also carries an `ESOL predicted log solubility in mols per litre` column,
which is Delaney's own model's output — **not** a feature, and never used here.

`Lipophilicity.csv` holds experimental octanol/water distribution coefficients
(logD at pH 7.4) curated from ChEMBL, as selected by MoleculeNet.
