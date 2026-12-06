#!/usr/bin/env python3
"""CS330 competition prediction script (standard interface).

    python predict.py --input /data/test_features.csv \
                      --model /submission/model.joblib \
                      --output /output/predictions.csv

Reads the blind-test features, applies the same preprocessing as train.py,
and writes observation_id,predicted_probability for every input row.
Must exit with status 0 on success. No network access is available and
nothing can be installed at evaluation time.
"""
import argparse
import sys

import joblib
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV of features (no label column)")
    ap.add_argument("--model", required=True, help="path to the saved model")
    ap.add_argument("--output", required=True, help="where to write predictions.csv")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    model, features = bundle["model"], bundle["features"]

    df = pd.read_csv(a.input, dtype={"observation_id": str})
    missing = [c for c in features if c not in df.columns]
    if missing:
        sys.exit(f"input is missing feature columns: {missing}")

    X = df[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    proba = model.predict_proba(X)[:, 1]
    proba = np.clip(proba, 0.0, 1.0)           # guard against tiny numerical overshoot

    out = pd.DataFrame({"observation_id": df["observation_id"], "predicted_probability": proba})
    out.to_csv(a.output, index=False, float_format="%.6f")
    print(f"wrote {len(out)} predictions to {a.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
