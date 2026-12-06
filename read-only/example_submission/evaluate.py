#!/usr/bin/env python3
"""Scores a predictions file the same way the competition server does.

    python evaluate.py predictions.csv /path/to/student_data/validation.csv

predictions.csv : the file your predict.py writes
                  (observation_id,predicted_probability)
labels file     : any CSV with observation_id and AAER_related columns,
                  e.g. validation.csv, or a held-out part of train.csv

The ranking metric, AUPRC, is scikit-learn's average_precision_score, exactly
as on the server. Only evaluate on rows your model was NOT trained on: the
saved example model is refit on train + validation, so its validation score
is optimistic. Use train.py's validation output or cross-validation instead.
"""
import argparse
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", help="CSV with observation_id,predicted_probability")
    ap.add_argument("labels", help="CSV with observation_id and AAER_related")
    ap.add_argument("--threshold", type=float, default=0.5, help="cut-off for the F1 shown for reference")
    a = ap.parse_args()

    pred = pd.read_csv(a.predictions, dtype={"observation_id": str})
    lab = pd.read_csv(a.labels, dtype={"observation_id": str}, usecols=["observation_id", "AAER_related"])
    for name, df, col in (("predictions", pred, "predicted_probability"), ("labels", lab, "AAER_related")):
        if "observation_id" not in df.columns or col not in df.columns:
            sys.exit(f"{name} file needs columns observation_id and {col}")
    df = lab.merge(pred[["observation_id", "predicted_probability"]], on="observation_id", how="left")
    missing = int(df["predicted_probability"].isna().sum())
    if missing:
        sys.exit(f"{missing} labelled rows have no prediction (e.g. {df.loc[df.predicted_probability.isna(), 'observation_id'].head(3).tolist()})")
    y, p = df["AAER_related"].astype(int), df["predicted_probability"].astype(float)
    if y.nunique() < 2:
        sys.exit("the labels contain only one class; AUPRC is undefined")

    auprc = average_precision_score(y, p)
    print(f"rows scored      {len(df)}  ({int(y.sum())} positive)")
    print(f"AUPRC (ranking)  {auprc:.4f}")
    print(f"  random guess   {y.mean():.4f}   <- AUPRC of a model with no skill = the positive rate")
    print(f"AUROC            {roc_auc_score(y, p):.4f}   (random = 0.5)")
    print(f"F1 @ {a.threshold:<11g} {f1_score(y, (p >= a.threshold).astype(int), zero_division=0):.4f}   (reference only; not used for ranking)")
    if set(p.round(6).unique()) <= {0.0, 1.0}:
        print("warning: predictions are all 0/1. Write probabilities (predict_proba(...)[:, 1]); 0/1 labels waste most of AUPRC.")


if __name__ == "__main__":
    main()
