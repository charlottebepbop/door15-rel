Test cohort: 2203 orders outstanding at 2018-08-15, 321 late (0.146).
Already past the promised date at the anchor: share 0.034, late rate 1.000; not yet overdue late rate 0.116.

| Model | ROC-AUC (95% CI) | AP (95% CI) | Top 10% late hits (recall) | Lift top 10% | AUC, not yet overdue |
|---|---|---|---|---|---|
| Rule: earliest promised delivery date | 0.882 (0.864 to 0.899) | 0.666 (0.619 to 0.709) | 157/321 (0.489) | 4.90 | 0.846 |
| TabPFN-Rel (linked tables, hosted) | 0.868 (0.846 to 0.891) | 0.679 (0.632 to 0.725) | 158/321 (0.492) | 4.93 | 0.829 |
| TabPFN on hand-flattened table + seller history | 0.866 (0.844 to 0.890) | 0.681 (0.633 to 0.726) | 161/321 (0.502) | 5.02 | 0.826 |
| TabPFN on hand-flattened table, without delivery history | 0.835 (0.807 to 0.864) | 0.661 (0.612 to 0.709) | 161/321 (0.502) | 5.02 | 0.786 |
| LightGBM on hand-flattened table + seller history | 0.866 (0.844 to 0.889) | 0.660 (0.607 to 0.709) | 164/321 (0.511) | 5.12 | 0.828 |
| LightGBM on hand-flattened table, without delivery history | 0.823 (0.794 to 0.850) | 0.622 (0.568 to 0.674) | 162/321 (0.505) | 5.05 | 0.771 |
| Rule: already past the promised date | 0.615 (0.594 to 0.640) | 0.343 (0.302 to 0.386) | 91/321 (0.283) | 2.84 | n/a |

Paired bootstrap, TabPFN-Rel minus the other model (mean and 95% CI):

| Other model | ROC-AUC diff | AP diff | Not-yet-overdue AUC diff |
|---|---|---|---|
| Rule: earliest promised delivery date | -0.013 (-0.027 to +0.001) | +0.014 (-0.005 to +0.033) | -0.017 (-0.034 to -0.001) |
| TabPFN on hand-flattened table + seller history | +0.002 (-0.008 to +0.013) | -0.001 (-0.014 to +0.012) | +0.003 (-0.011 to +0.016) |
| TabPFN on hand-flattened table, without delivery history | +0.033 (+0.016 to +0.050) | +0.018 (+0.001 to +0.036) | +0.044 (+0.022 to +0.065) |
| LightGBM on hand-flattened table + seller history | +0.002 (-0.010 to +0.014) | +0.019 (-0.002 to +0.041) | +0.001 (-0.014 to +0.016) |
| LightGBM on hand-flattened table, without delivery history | +0.045 (+0.028 to +0.063) | +0.056 (+0.031 to +0.084) | +0.058 (+0.034 to +0.079) |
| Rule: already past the promised date | +0.253 (+0.227 to +0.278) | +0.337 (+0.297 to +0.375) | n/a |
