
### ESOL solubility (n = 1117) — RMSE (log mol/L), mean ± sd over 5 seeds

| Model | random | scaffold | cluster | scaffold vs random | cluster vs random |
|---|---|---|---|---|---|
| Train-mean baseline | 2.123 ± 0.103 | 2.395 ± 0.416 | 2.018 ± 0.192 | +13 % | -5 % |
| Ridge regression | 1.023 ± 0.041 | 1.410 ± 0.085 | 1.208 ± 0.092 | +38 % | +18 % |
| Random forest | 0.781 ± 0.085 | 1.304 ± 0.181 | 1.001 ± 0.142 | +67 % | +28 % |
| Gradient boosting | 0.624 ± 0.044 | 0.884 ± 0.095 | 0.678 ± 0.026 | +42 % | +9 % |

_R² on the same runs (mean over seeds):_

| Model | random | scaffold | cluster |
|---|---|---|---|
| Train-mean baseline | -0.006 | -0.255 | -0.036 |
| Ridge regression | 0.766 | 0.552 | 0.622 |
| Random forest | 0.863 | 0.626 | 0.739 |
| Gradient boosting | 0.913 | 0.819 | 0.882 |

### Lipophilicity logD (n = 4200) — RMSE (log units), mean ± sd over 5 seeds

| Model | random | scaffold | cluster | scaffold vs random | cluster vs random |
|---|---|---|---|---|---|
| Train-mean baseline | 1.205 ± 0.031 | 1.193 ± 0.065 | 1.213 ± 0.069 | -1 % | +1 % |
| Ridge regression | 0.808 ± 0.036 | 0.861 ± 0.033 | 0.980 ± 0.020 | +7 % | +21 % |
| Random forest | 0.770 ± 0.022 | 0.833 ± 0.051 | 0.930 ± 0.037 | +8 % | +21 % |
| Gradient boosting | 0.671 ± 0.031 | 0.723 ± 0.031 | 0.814 ± 0.037 | +8 % | +21 % |

_R² on the same runs (mean over seeds):_

| Model | random | scaffold | cluster |
|---|---|---|---|
| Train-mean baseline | -0.001 | -0.011 | -0.014 |
| Ridge regression | 0.550 | 0.470 | 0.331 |
| Random forest | 0.591 | 0.507 | 0.403 |
| Gradient boosting | 0.690 | 0.627 | 0.540 |

### Split statistics

| Dataset | Split | Groups | Largest group | Molecules in singleton groups | Mean nearest-neighbour similarity of test set |
|---|---|---|---|---|---|
| esol | random | — | — | — | 0.562 |
| esol | scaffold | 269 | 316 | 18 % | 0.434 |
| esol | cluster | 346 | 81 | 18 % | 0.433 |
| lipo | random | — | — | — | 0.647 |
| lipo | scaffold | 2408 | 76 | 44 % | 0.566 |
| lipo | cluster | 1081 | 94 | 15 % | 0.404 |

### Welch t-test against the random split (5 seeds)

| Dataset | Model | Split | RMSE (random) | RMSE (split) | p |
|---|---|---|---|---|---|
| esol | Gradient boosting | cluster | 0.624 | 0.678 | 0.0514 |
| esol | Gradient boosting | scaffold | 0.624 | 0.884 | 0.0018 |
| esol | Train-mean baseline | cluster | 2.123 | 2.018 | 0.3217 |
| esol | Train-mean baseline | scaffold | 2.123 | 2.395 | 0.2216 |
| esol | Random forest | cluster | 0.781 | 1.001 | 0.0225 |
| esol | Random forest | scaffold | 0.781 | 1.304 | 0.0013 |
| esol | Ridge regression | cluster | 1.023 | 1.208 | 0.0074 |
| esol | Ridge regression | scaffold | 1.023 | 1.410 | 0.0001 |
| lipo | Gradient boosting | cluster | 0.671 | 0.814 | 0.0002 |
| lipo | Gradient boosting | scaffold | 0.671 | 0.723 | 0.0286 |
| lipo | Train-mean baseline | cluster | 1.205 | 1.213 | 0.8170 |
| lipo | Train-mean baseline | scaffold | 1.205 | 1.193 | 0.7208 |
| lipo | Random forest | cluster | 0.770 | 0.930 | 0.0001 |
| lipo | Random forest | scaffold | 0.770 | 0.833 | 0.0482 |
| lipo | Ridge regression | cluster | 0.808 | 0.980 | 0.0001 |
| lipo | Ridge regression | scaffold | 0.808 | 0.861 | 0.0407 |

### Error against similarity to the nearest training molecule

Gradient boosting, all three splits and all five seeds pooled.

| Dataset | Similarity bin | Test molecules | RMSE | Bias |
|---|---|---|---|---|
| esol | <0.3 | 567 | 0.946 | +0.110 |
| esol | 0.3-0.4 | 714 | 0.831 | +0.029 |
| esol | 0.4-0.5 | 616 | 0.729 | +0.043 |
| esol | 0.5-0.6 | 640 | 0.574 | -0.003 |
| esol | 0.6-0.8 | 601 | 0.603 | +0.083 |
| esol | >0.8 | 207 | 0.588 | +0.141 |
| lipo | <0.3 | 1536 | 0.975 | +0.080 |
| lipo | 0.3-0.4 | 2759 | 0.834 | +0.021 |
| lipo | 0.4-0.5 | 1691 | 0.797 | +0.053 |
| lipo | 0.5-0.6 | 1440 | 0.711 | +0.037 |
| lipo | 0.6-0.8 | 3716 | 0.604 | -0.007 |
| lipo | >0.8 | 1458 | 0.483 | -0.010 |
