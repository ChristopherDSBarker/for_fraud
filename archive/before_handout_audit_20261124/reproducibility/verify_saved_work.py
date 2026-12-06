"""Verify existing evidence without training or opening blind features/outcomes.

Run from any folder: python /path/to/reproducibility/verify_saved_work.py
PASS means the named engineering check passed, not that the project is complete.
This program prints JSON to the terminal and never writes project files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

PROJECT = Path(__file__).resolve().parents[1]
FEATURES = ['accounts_receivable', 'asset_growth', 'roa', 'accruals']
RELEASES = [
    ('original', 'completion_m4_m7/snapshot_release_v2', 'completion_m4_m7/blind_submission'),
    ('capacity_revision', 'revision_20261117/capacity_release',
     'revision_20261117/capacity_blind_submission'),
]


def sha(path):
    """A fingerprint changes if even one byte of a saved file changes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    # Explicit exceptions still work when Python is launched with optimization.
    if not condition:
        raise ValueError(message)


def verify_release(project, release_name, submission_name):
    """Check the lock, linked receipt, IDs, probabilities and frozen cutoffs.

    Read preserved predictions only. Do not reopen the blind input to score it.
    A matching local receipt proves preservation, not an external upload.
    """
    release = project / release_name
    submission = project / submission_name
    lock = json.loads((release / 'snapshot_lock.json').read_text())
    receipt = json.loads((submission / 'prediction_receipt.json').read_text())
    require(lock['features'] == FEATURES, 'Frozen feature list differs')
    for name, expected in lock['file_hashes'].items():
        require(sha(release / name) == expected, f'Frozen file changed: {name}')
    for name, expected in lock['source_hashes'].items():
        require(sha(project / 'Account_CS_data' / name) == expected,
                f'Development source changed: {name}')
    require(sha(release / 'snapshot_lock.json') == receipt['snapshot_lock_sha256'],
            'Receipt does not match this release')
    require(sha(submission / 'predictions.csv') == receipt['predictions_sha256'],
            'Preserved predictions changed')
    predictions = pd.read_csv(submission / 'predictions.csv')
    require(len(predictions) == receipt['rows'], 'Prediction row count differs')
    require(predictions.observation_id.notna().all()
            and predictions.observation_id.is_unique, 'Prediction IDs invalid')
    require('AAER_related' not in predictions, 'Unexpected outcome in blind predictions')
    for model, settings in lock['models'].items():
        scores = predictions[f'{model}_score']
        require(np.isfinite(scores).all() and scores.between(0, 1).all(),
                f'{model}: invalid probability')
        require(np.array_equal((scores >= settings['threshold']).astype(int),
                               predictions[f'{model}_prediction']),
                f'{model}: binary flags differ from frozen cutoff')
    return {'rows': len(predictions), 'thresholds': {
        model: item['threshold'] for model, item in lock['models'].items()},
        'blind_data_read_at_lock': lock.get('blind_data_read_at_lock'),
        'external_submission_verified': False}


def verify_validation(project):
    """Recalculate published validation metrics from saved scores, without fit()."""
    folder = project / 'artifacts/m5_development'
    predictions = pd.read_csv(folder / 'validation_predictions.csv')
    published = pd.read_csv(folder / 'validation_metrics.csv').set_index('model')
    supplied = pd.read_csv(project / 'Account_CS_data/validation.csv')
    require(predictions.observation_id.is_unique
            and set(predictions.observation_id) == set(supplied.observation_id),
            'Validation predictions must cover the supplied observations exactly')
    expected_y = supplied.set_index('observation_id').AAER_related.loc[predictions.observation_id].to_numpy()
    y = predictions.AAER_related
    require(np.array_equal(y.to_numpy(), expected_y),
            'Saved validation labels do not match the faculty source by observation ID')
    require(y.notna().all() and set(y.unique()) == {0, 1}, 'Validation labels invalid')
    results = []
    for model, row in published.iterrows():
        scores = predictions[f'{model}_score']
        flags = (scores >= row.threshold).astype(int)
        require(np.array_equal(flags, predictions[f'{model}_yhat']),
                f'{model}: saved validation flags differ')
        tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
        measured = dict(average_precision=average_precision_score(y, scores),
                        auroc=roc_auc_score(y, scores),
                        precision=precision_score(y, flags, zero_division=0),
                        recall=recall_score(y, flags, zero_division=0),
                        f1=f1_score(y, flags, zero_division=0),
                        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
        for name, value in measured.items():
            require(np.isclose(value, row[name], atol=1e-12, rtol=0),
                    f'{model}: published {name} differs from saved predictions')
        results.append(dict(model=model, **measured))
    return results


def check_packages(project):
    """Compare bytes rather than modification dates; older files can be correct."""
    results = []
    manifest = json.loads((project / 'submission/Repository_Manifest.json').read_text())
    for filename, expected in manifest['package_sha256'].items():
        require(sha(project / 'submission' / filename) == expected,
                f'Package fingerprint differs: {filename}')
    for filename in ['Integrated_Project_Report.pdf', 'Final_Presentation.pptx']:
        # Export copies exist in the working repo. A downloaded handoff may have
        # only submission exports; their manifest fingerprints were checked above.
        working_export = project / 'write_up' / filename
        if working_export.is_file():
            require((project / 'submission' / filename).read_bytes() == working_export.read_bytes(),
                    f'Submission copy is stale: {filename}')
    for filename in ['Source_Code.zip', 'Supporting_Artifacts.zip']:
        with zipfile.ZipFile(project / 'submission' / filename) as archive:
            require(archive.testzip() is None, f'ZIP corruption: {filename}')
            names = archive.namelist()
            require(len(names) == len(set(names)), f'Duplicate ZIP entries: {filename}')
            expected_members = manifest['archive_members'][filename]
            require(set(names) == set(expected_members), f'Archive membership differs: {filename}')
            for name in names:
                if name.endswith('/'):
                    continue
                source = (project / name).resolve()
                require(project.resolve() in source.parents, 'ZIP path escapes project')
                require(source.is_file(), f'Archived source is missing: {name}')
                require(archive.read(name) == source.read_bytes(), f'Stale ZIP entry: {name}')
                require(sha(source) == expected_members[name], f'Archived fingerprint differs: {name}')
            results.append({'archive': filename, 'entries': len(names), 'matches_repo': True})
    return results


def run(project=PROJECT, packages=True):
    """Return engineering evidence, the next evaluation step and documented limits."""
    project = Path(project).resolve()
    train = pd.read_csv(project / 'Account_CS_data/train.csv', dtype={'CIK': 'string'})
    validation = pd.read_csv(project / 'Account_CS_data/validation.csv', dtype={'CIK': 'string'})
    require(not (set(train.CIK) & set(validation.CIK)), 'Company overlap across splits')
    require(not (set(train.observation_id) & set(validation.observation_id)),
            'Observation IDs overlap across splits')
    for frame in [train, validation]:
        require(not frame.duplicated(['CIK', 'fiscal_year']).any(), 'Duplicate firm-years')
        require(frame.observation_id.is_unique, 'Duplicate observation IDs')
    evidence = {'scope': 'Engineering verification of saved work; no model fitting',
                'train_rows': len(train), 'validation_rows': len(validation),
                'firm_overlap': 0, 'validation_metrics': verify_validation(project),
                'releases': {name: verify_release(project, release, submission)
                             for name, release, submission in RELEASES},
                'blind_inputs_or_outcomes_opened': False,
                'milestones_all_complete': False,
                'waiting_checkpoint': 'M6B: outcome release for blind evaluation',
                'documented_limits_and_team_tasks': [
                               'Official release selection; capacity revision followed earlier blind scores',
                               'Full extension benchmark/metric reading and actual joint judgment',
                               'Unresolved source definitions and historical availability',
                               'Substantive joint defense; preparation is not the event']}
    if packages:
        evidence['packages'] = check_packages(project)
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--skip-packages', action='store_true',
                        help='Check saved research evidence before rebuilding export archives')
    args = parser.parse_args()
    print(json.dumps(run(args.project, packages=not args.skip_packages), indent=2))
