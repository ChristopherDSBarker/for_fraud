# CS330 Lab 3 — Cloud-Based SVM

## Data and method

We prepared the official labeled `train.csv` using six financial predictors:
total_assets, revenue, net_income, operating_cash_flow, cash, current_ratio. These cover company size, sales, earnings, operating cash
flow, cash holdings, and short-term liquidity. We predicted `AAER_related` and
grouped by `CIK`. The split contained 1053 training rows
from 678 companies and 256
holdout rows from 170 companies. Company overlap
was zero. The holdout contained 58 positives.

Each fit learned median imputation and standard scaling from its training
rows. The baseline was a balanced RBF SVM with C=1 and gamma=scale. We compared
nine configurations with three company-grouped folds and four workers. The
winning settings were {'svm__C': 10, 'svm__gamma': 'scale'}, with mean CV F1
0.3939. The full search took 3.180 seconds.

## Results on held-out companies

| Model | Precision | Recall | F1 | False positives |
|---|---:|---:|---:|---:|
| Baseline | 0.2371 | 0.7931 | 0.3651 | 148 |
| CV winner | 0.2328 | 0.7586 | 0.3563 | 145 |

The tuned model's holdout F1 minus the baseline F1 was
-0.0088. These results come from one holdout split.
The saved pipeline is the CV winner refitted on the training partition.

## Independent experiment D

We timed the same 2×2 grid and the same three folds with one worker and four
workers, with refitting disabled in both comparisons. One worker took
0.694 seconds (best CV F1 0.2902).
Four workers took 0.369 seconds (best CV F1
0.2902). This single timing pair can reflect worker startup,
pool reuse from the full search, and run order as well as parallelism.

## Run environment and VM evidence

Platform: Linux-7.0.0-1017-gcp-x86_64-with-glibc2.43. Python: 3.14.4.
scikit-learn: 1.9.1.
Attach evidence of the Google Cloud VM and the actual terminal run here.
