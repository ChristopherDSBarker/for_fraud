"""Evaluate preserved project scores against supplied outcomes without fitting.

Example, from the project root:
    /usr/bin/python3 reproducibility/evaluate_preserved_blind.py \
        --labels /path/to/released_outcomes.csv --out /path/to/new_results

The caller must supply genuine released outcomes. Binary values and matching IDs
can be validated computationally; they cannot authenticate the outcomes' origin.
The original label file is fingerprinted, including any extra population rows.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from verify_saved_work import PROJECT, RELEASES, sha, verify_release


def align_outcomes(predictions, outcomes):
    """Align by ID, never row position; retain the whole preserved population."""
    for name, frame in [('predictions', predictions), ('outcomes', outcomes)]:
        if frame.columns.duplicated().any() or 'observation_id' not in frame:
            raise ValueError(name + ': missing or duplicate identifier columns')
        ids = frame.observation_id
        if frame.empty or ids.isna().any() or ids.astype(str).str.strip().eq('').any() or ids.duplicated().any():
            raise ValueError(name + ': empty data or missing/duplicate IDs')
    if 'AAER_related' not in outcomes or not outcomes.AAER_related.isin([0, 1]).all():
        raise ValueError('Outcomes must contain nonmissing binary AAER_related values')
    if 'AAER_related' in predictions:
        raise ValueError('Preserved predictions must not contain outcomes')
    missing = set(predictions.observation_id) - set(outcomes.observation_id)
    if missing:
        raise ValueError('Missing outcomes for preserved IDs: ' + ', '.join(sorted(missing)[:5]))
    # A faculty release may cover several populations. Its extra IDs are counted
    # in the receipt; they never alter which 339 project observations are scored.
    aligned = predictions.merge(outcomes[['observation_id', 'AAER_related']],
                                on='observation_id', how='left', validate='one_to_one')
    return aligned, len(outcomes) - len(aligned)


def evaluate_predictions(predictions, outcomes, thresholds):
    """Return all metrics and case labels; undefined metrics remain missing."""
    data, extra_rows = align_outcomes(predictions, outcomes)
    y = data.AAER_related.to_numpy(dtype=int)
    records = []
    for model in ['model1', 'model2']:
        score = data[model + '_score'].to_numpy(dtype=float)
        flag = data[model + '_prediction'].to_numpy()
        threshold = float(thresholds[model])
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(model + ': invalid threshold')
        if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
            raise ValueError(model + ': invalid probabilities')
        if not np.array_equal(flag, (score >= threshold).astype(int)):
            raise ValueError(model + ': preserved flags differ from the frozen cutoff')
        tn, fp, fn, tp = map(int, confusion_matrix(y, flag, labels=[0, 1]).ravel())
        # Dividing only when the denominator exists avoids disguising an
        # undefined precision or recall as a measured zero.
        records.append(dict(model=model, threshold=threshold, rows=len(y),
            positives=int(y.sum()), prevalence=float(y.mean()),
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn) if tp + fn else None,
            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            auroc=float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
            average_precision=float(average_precision_score(y, score)) if y.sum() else None,
            tn=tn, fp=fp, fn=fn, tp=tp))
        data[model + '_case_type'] = np.where(flag == 1, np.where(y == 1, 'TP', 'FP'),
                                             np.where(y == 1, 'FN', 'TN'))
    # An error classification identifies what happened, not its accounting cause.
    data['models_disagree'] = data.model1_prediction.ne(data.model2_prediction)
    return pd.DataFrame(records), data, extra_rows


def evaluate(project, labels_path, output):
    """Check both locks first, then save a new result directory atomically."""
    project, labels_path, output = map(lambda p: Path(p).resolve(), (project, labels_path, output))
    if output.exists():
        raise ValueError('Output already exists; choose a new directory to preserve earlier work')
    # Results belong outside source data, releases and report/presentation files.
    for relative in ['Account_CS_data', 'read-only', 'reference', 'artifacts',
                     'write_up', 'submission', *[r for _, r, _ in RELEASES],
                     *[s for _, _, s in RELEASES]]:
        protected = project / relative
        if output == protected or protected in output.parents:
            raise ValueError('Output would write into protected project evidence')
    for _, release, submission in RELEASES:
        verify_release(project, release, submission)
    label_hash = sha(labels_path)
    outcomes = pd.read_csv(labels_path, dtype={'observation_id': 'string'})
    if sha(labels_path) != label_hash:
        raise ValueError('Outcome file changed while being read')
    all_metrics, all_cases, extra_counts = [], [], {}
    expected_ids = None
    for role, release, submission in RELEASES:
        lock = json.loads((project / release / 'snapshot_lock.json').read_text())
        predictions = pd.read_csv(project / submission / 'predictions.csv',
                                  dtype={'observation_id': 'string'})
        ids = set(predictions.observation_id)
        if expected_ids is not None and ids != expected_ids:
            raise ValueError('The two releases do not cover the same observations')
        expected_ids = ids
        metrics, cases, extra = evaluate_predictions(predictions, outcomes,
            {model: settings['threshold'] for model, settings in lock['models'].items()})
        all_metrics.append(metrics.assign(release=role))
        all_cases.append(cases.assign(release=role))
        extra_counts[role] = extra
    metrics, cases = pd.concat(all_metrics, ignore_index=True), pd.concat(all_cases, ignore_index=True)
    # Keep actual feature values beside cases to support later domain reasoning.
    # This reads the already-scored input; it performs no inference or selection.
    features_path = project / 'Account_CS_data/blind_test_features.csv'
    receipt_path = project / RELEASES[0][2] / 'prediction_receipt.json'
    prediction_receipt = json.loads(receipt_path.read_text())
    if sha(features_path) != prediction_receipt['input_sha256']:
        raise ValueError('Blind feature context differs from the preserved prediction input')
    features = pd.read_csv(features_path, dtype={'observation_id': 'string'})
    context = [c for c in features if c not in cases.columns or c == 'observation_id']
    cases = cases.merge(features[context], on='observation_id', how='left', validate='many_to_one')
    receipt = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        labels_path=str(labels_path), labels_sha256=label_hash, source_outcome_rows=len(outcomes),
        additional_source_rows_excluded=extra_counts, evaluated_rows_per_release=len(expected_ids),
        primary_release='original', secondary_release='capacity_revision',
        models_refitted=False, thresholds_changed=False,
        outcome_origin='Caller-supplied released outcomes; provenance requires source documentation',
        case_interpretation='Case categories and financial context computed; accounting causes require interpretation',
        undefined_metrics='Empty CSV field / JSON null; no denominator or only one class as applicable',
        inputs={str(Path(r) / 'snapshot_lock.json'): sha(project / r / 'snapshot_lock.json')
                for _, r, _ in RELEASES},
        prediction_hashes={s: sha(project / s / 'predictions.csv') for _, _, s in RELEASES})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='blind_evaluation_', dir=output.parent) as temporary:
        staged = Path(temporary) / 'results'
        staged.mkdir()
        metrics.to_csv(staged / 'blind_metrics.csv', index=False)
        cases.to_csv(staged / 'blind_case_review.csv', index=False)
        cases.loc[cases.models_disagree].to_csv(staged / 'model_disagreements.csv', index=False)
        # The orientation is explicit: rows are actual classes and columns are
        # predicted classes. Counts sum to the unchanged population for each model.
        matrices = {role: {} for role, _, _ in RELEASES}
        for row in metrics.itertuples():
            matrices[row.release][row.model] = {
                'row_order': ['actual negative', 'actual positive'],
                'column_order': ['predicted negative', 'predicted positive'],
                'values': [[int(row.tn), int(row.fp)], [int(row.fn), int(row.tp)]]}
        (staged / 'confusion_matrices.json').write_text(json.dumps(matrices, indent=2) + '\n')
        receipt['output_sha256'] = {p.name: sha(p) for p in staged.iterdir()}
        (staged / 'evaluation_receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        # Rename publishes complete outputs together, without overwriting a run.
        if output.exists():
            raise ValueError('Output appeared during evaluation; preserving both sources')
        staged.rename(output)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(evaluate(args.project, args.labels, args.out).to_string(index=False))
    print('Saved metrics and case evidence. Accounting interpretation remains a separate analysis step.')
