"""Run the CS330 Lab 3 workflow with the official labeled training CSV."""

# %% Load and prepare official training data
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRAIN = Path(os.environ.get("LAB3_TRAIN", "train.csv"))
OUTPUT = Path(os.environ.get("LAB3_OUTPUT", "lab3_results"))
FEATURES = ["total_assets", "revenue", "net_income", "operating_cash_flow", "cash", "current_ratio"]
GROUP, TARGET = "CIK", "AAER_related"
SEED, JOBS = 42, 4

if not TRAIN.is_file():
    raise FileNotFoundError(f"Upload the official train.csv before running. Expected {TRAIN.resolve()}")

raw = pd.read_csv(TRAIN, dtype={GROUP: "string"})
required = [GROUP, TARGET, *FEATURES]
missing_columns = set(required) - set(raw.columns)
if missing_columns:
    raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

groups = raw[GROUP].str.strip()
if groups.isna().any() or groups.eq("").any():
    raise ValueError("Every training record needs a CIK.")
if raw[TARGET].isna().any() or set(raw[TARGET].unique()) != {0, 1}:
    raise ValueError("The training CSV must contain both binary labels and no missing labels.")

X = raw[FEATURES].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
y = raw[TARGET].astype(int)
print(f"Source: {TRAIN.resolve()} | Rows: {len(raw)} | Companies: {groups.nunique()}")
print("Missing feature values:\n", X.isna().sum().to_string())

# %% Create and check the company-disjoint holdout and CV folds
splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
a, b = next(splitter.split(X, y, groups))
X_train, y_train, g_train = X.iloc[a], y.iloc[a], groups.iloc[a]
X_holdout, y_holdout, g_holdout = X.iloc[b], y.iloc[b], groups.iloc[b]

def describe_split(fit_y, score_y, fit_groups, score_groups):
    overlap = set(fit_groups) & set(score_groups)
    if overlap or fit_y.nunique() != 2 or score_y.nunique() != 2:
        raise ValueError("Split requires disjoint companies and both classes on each side.")
    return {
        "fit_rows": len(fit_y),
        "score_rows": len(score_y),
        "fit_companies": int(fit_groups.nunique()),
        "score_companies": int(score_groups.nunique()),
        "fit_positives": int(fit_y.sum()),
        "score_positives": int(score_y.sum()),
        "company_overlap": len(overlap),
    }

holdout_split = describe_split(y_train, y_holdout, g_train, g_holdout)
cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
fold_checks = []
for fit, score in cv.split(X_train, y_train, g_train):
    fold_checks.append(describe_split(
        y_train.iloc[fit], y_train.iloc[score], g_train.iloc[fit], g_train.iloc[score]
    ))
    if not X_train.iloc[fit].notna().any().all():
        raise ValueError("A feature is entirely missing in a CV training fold.")
print("Holdout split:", holdout_split)
print("CV fold checks:", fold_checks)

# %% Fit the baseline and tune the RBF SVM on training companies
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", class_weight="balanced")),
])
grid = {"svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.01, 0.1]}

def run_search(params, workers, *, refit=True, verbose=0):
    search = GridSearchCV(
        pipeline, params, scoring="f1", cv=cv, n_jobs=workers,
        pre_dispatch=workers, refit=refit, error_score="raise", verbose=verbose,
    )
    start = perf_counter()
    search.fit(X_train, y_train, groups=g_train)
    return search, perf_counter() - start

pipeline.fit(X_train, y_train)
search, search_seconds = run_search(grid, JOBS, verbose=1)

# %% Independent experiment D: time the same small grid with one and four workers
small_grid = {"svm__C": [0.1, 1], "svm__gamma": ["scale", 0.01]}
timings = []
for workers in [1, 4]:
    trial, seconds = run_search(small_grid, workers, refit=False)
    timings.append({"n_jobs": workers, "seconds": seconds, "cv_f1": float(trial.best_score_)})
print("Timing experiment:", timings)

# %% Score the held-out companies and save evidence
def evaluate(estimator):
    predicted = estimator.predict(X_holdout)
    tn, fp, fn, tp = confusion_matrix(y_holdout, predicted, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_holdout, predicted, zero_division=0),
        "recall": recall_score(y_holdout, predicted, zero_division=0),
        "f1": f1_score(y_holdout, predicted, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

summary = {
    "source": TRAIN.name,
    "python": platform.python_version(),
    "platform": platform.platform(),
    "scikit_learn": sklearn.__version__,
    "features": FEATURES,
    "target": TARGET,
    "group": GROUP,
    "seed": SEED,
    "holdout_split": holdout_split,
    "cv_fold_checks": fold_checks,
    "baseline_holdout": evaluate(pipeline),
    "tuned_holdout": evaluate(search),
    "best_params": search.best_params_,
    "best_mean_cv_f1": float(search.best_score_),
    "full_search_seconds": search_seconds,
    "timing_experiment": timings,
}
OUTPUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(search.cv_results_).to_csv(OUTPUT / "svm_cv_results.csv", index=False)
pd.DataFrame(timings).to_csv(OUTPUT / "svm_timing.csv", index=False)
joblib.dump(search.best_estimator_, OUTPUT / "svm_pipeline.joblib")
(OUTPUT / "svm_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"Saved lab results in {OUTPUT.resolve()}")

# %% Write a short report from this run
baseline = summary["baseline_holdout"]
tuned = summary["tuned_holdout"]

def metric_row(name, values):
    return (
        f'| {name} | {values["precision"]:.4f} | {values["recall"]:.4f} | '
        f'{values["f1"]:.4f} | {values["fp"]} |'
    )

report = f"""# CS330 Lab 3 — Cloud-Based SVM

## Data and method

We prepared the official labeled `{TRAIN.name}` using six financial predictors:
{", ".join(FEATURES)}. These cover company size, sales, earnings, operating cash
flow, cash holdings, and short-term liquidity. We predicted `{TARGET}` and
grouped by `{GROUP}`. The split contained {holdout_split['fit_rows']} training rows
from {holdout_split['fit_companies']} companies and {holdout_split['score_rows']}
holdout rows from {holdout_split['score_companies']} companies. Company overlap
was zero. The holdout contained {holdout_split['score_positives']} positives.

Each fit learned median imputation and standard scaling from its training
rows. The baseline was a balanced RBF SVM with C=1 and gamma=scale. We compared
nine configurations with three company-grouped folds and four workers. The
winning settings were {search.best_params_}, with mean CV F1
{search.best_score_:.4f}. The full search took {search_seconds:.3f} seconds.

## Results on held-out companies

| Model | Precision | Recall | F1 | False positives |
|---|---:|---:|---:|---:|
{metric_row("Baseline", baseline)}
{metric_row("CV winner", tuned)}

The tuned model's holdout F1 minus the baseline F1 was
{tuned['f1'] - baseline['f1']:+.4f}. These results come from one holdout split.
The saved pipeline is the CV winner refitted on the training partition.

## Independent experiment D

We timed the same 2×2 grid and the same three folds with one worker and four
workers, with refitting disabled in both comparisons. One worker took
{timings[0]['seconds']:.3f} seconds (best CV F1 {timings[0]['cv_f1']:.4f}).
Four workers took {timings[1]['seconds']:.3f} seconds (best CV F1
{timings[1]['cv_f1']:.4f}). This single timing pair can reflect worker startup,
pool reuse from the full search, and run order as well as parallelism.

## Run environment and VM evidence

Platform: {summary['platform']}. Python: {summary['python']}.
scikit-learn: {summary['scikit_learn']}.
Attach evidence of the Google Cloud VM and the actual terminal run here.
"""
(OUTPUT / "lab3_report.md").write_text(report)
