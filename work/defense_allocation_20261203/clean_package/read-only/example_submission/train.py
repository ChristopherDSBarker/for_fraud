#!/usr/bin/env python3
"""Baseline for the CS330 competition: gradient-boosted trees on EDGAR fundamentals.

    python train.py --train train.csv --validation validation.csv --output model.joblib

  --train       labelled CSV to train on        (default: the bundled sample_train.csv)
  --validation  labelled CSV to evaluate on     (default: the bundled sample_validation.csv)
  --output      where to save the model         (default: model.joblib)

Use any labelled files you like, e.g. student_data/train.csv and
student_data/validation.csv, or your own split. Run without arguments to try
the pipeline on the small bundled samples (not enough for a real model).

1. Trains on --train and reports AUPRC / AUROC on --validation (the competition
   metric is AUPRC: ~25% of firm-years are positive, so accuracy misleads).
2. Refits on train + validation and saves the model (--output) for predict.py.

The saved file is a dict: {"model": fitted Pipeline, "features": [...]} so
predict.py always uses exactly the training columns, in the same order.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

LABEL = "AAER_related"
# Identifiers and free text are not features (and the blind test has no
# CIK / ticker / company_name at all).
NON_FEATURES = {"observation_id", "CIK", "ticker", "company_name", "industry_description", LABEL}


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def make_model(seed):
    # HistGradientBoosting handles missing values natively (EDGAR gaps are
    # never zero-filled) and is insensitive to the heavy-tailed ratios.
    return Pipeline([
        ("gbt", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, class_weight="balanced", random_state=seed)),
    ])


def to_matrix(df, features):
    return df[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 330


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=os.path.join(HERE, "sample_train.csv"), help="labelled training CSV")
    ap.add_argument("--validation", default=os.path.join(HERE, "sample_validation.csv"), help="labelled validation CSV")
    ap.add_argument("--output", default="model.joblib", help="where to save the model")
    a = ap.parse_args()
    for f in (a.train, a.validation):
        if not os.path.isfile(f):
            sys.exit(f"File not found: {f}")
    if os.path.basename(a.train).startswith("sample_"):
        print("note: training on the small bundled SAMPLE data; use --train / --validation with the full files for a real model.")
    print(f"training data:   {a.train}\nvalidation data: {a.validation}")

    train = pd.read_csv(a.train, dtype={"observation_id": str})
    valid = pd.read_csv(a.validation, dtype={"observation_id": str})
    features = feature_columns(train)
    print(f"{len(train)} training rows, {len(valid)} validation rows, {len(features)} features")

    model = make_model(SEED).fit(to_matrix(train, features), train[LABEL].astype(int))
    p = model.predict_proba(to_matrix(valid, features))[:, 1]
    y = valid[LABEL].astype(int)
    print(f"validation AUPRC {average_precision_score(y, p):.4f} (random = {y.mean():.4f}), AUROC {roc_auc_score(y, p):.4f}")

    full = pd.concat([train, valid], ignore_index=True)
    final = make_model(SEED).fit(to_matrix(full, features), full[LABEL].astype(int))
    joblib.dump({"model": final, "features": features, "sklearn_version": sklearn.__version__}, a.output, compress=3)
    print(f"saved {a.output} (scikit-learn {sklearn.__version__}, numpy {np.__version__})")


if __name__ == "__main__":
    main()
