#!/usr/bin/env python3
"""Checks predictions.csv exactly like the competition server does (format only).

    python check_submission.py predictions.csv /path/to/student_data/blind_test_features.csv

Passing this check means the file will be accepted; it cannot tell you your
hidden score. Exit status 0 = OK, 1 = problems found.
"""
import csv
import math
import sys

REQUIRED = ("observation_id", "predicted_probability")
OPTIONAL = ("predicted_class",)


def main(pred_path, input_path):
    with open(input_path, newline="", encoding="utf-8-sig") as fh:
        expected = [r["observation_id"].strip() for r in csv.DictReader(fh)]
    exp = set(expected)
    with open(pred_path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return ["predictions file is empty"]
    header = [h.strip() for h in rows[0]]
    problems = []
    for c in REQUIRED:
        if c not in header:
            problems.append(f"missing column {c}")
    extra = [c for c in header if c not in REQUIRED + OPTIONAL]
    if extra:
        problems.append(f"unexpected columns {extra}")
    if problems:
        return problems
    i_id, i_p = header.index("observation_id"), header.index("predicted_probability")
    seen, dup, unknown, bad = set(), set(), set(), []
    body = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    for r in body:
        if len(r) != len(header):
            problems.append(f"row with {len(r)} fields: {r[:3]}")
            continue
        oid, val = r[i_id].strip(), r[i_p].strip()
        if oid in seen:
            dup.add(oid)
        seen.add(oid)
        if oid not in exp:
            unknown.add(oid)
        try:
            p = float(val)
            if not math.isfinite(p) or not 0.0 <= p <= 1.0:
                bad.append(oid)
        except ValueError:
            bad.append(oid)
    if len(body) != len(expected):
        problems.append(f"expected {len(expected)} rows, got {len(body)}")
    if dup:
        problems.append(f"duplicate ids: {sorted(dup)[:5]}")
    if unknown:
        problems.append(f"ids not in the input: {sorted(unknown)[:5]}")
    if bad:
        problems.append(f"probabilities must be finite numbers in [0, 1]: {bad[:5]}")
    if exp - seen:
        problems.append(f"missing ids: {sorted(exp - seen)[:5]}")
    return problems


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    found = main(sys.argv[1], sys.argv[2])
    if found:
        print("PROBLEMS:\n  " + "\n  ".join(found))
        sys.exit(1)
    print("OK: predictions file has the expected format.")
