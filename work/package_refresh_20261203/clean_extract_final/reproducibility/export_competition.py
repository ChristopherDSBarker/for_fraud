"""Export unchanged original-forest parameters into a separate competition ZIP.

This is serialization and inference verification, not model development.
Only saved model parameters and development validation data are used. Frozen
joblib/lock/prediction files are never written. No blind input is opened.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import zipfile
import joblib
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import risk_workflow  # Required only to read our own preserved pipeline.


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(out):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError('Use a new competition export directory')
    if any(part in out.parts for part in ['read-only', 'Account_CS_data']):
        raise ValueError('Cannot export into protected inputs')
    release = PROJECT / 'completion_m4_m7/snapshot_release_v2'
    lock = json.loads((release / 'snapshot_lock.json').read_text())
    source = release / 'model2.joblib'
    if digest(source) != lock['models']['model2']['model_sha256']:
        raise ValueError('Frozen forest hash mismatch')
    pipeline = joblib.load(source)
    steps = pipeline.named_steps
    estimator = steps['model']
    if list(estimator.classes_) != [0, 1]:
        raise ValueError('Unexpected class order')
    model = {'schema': 'frozen_forest_parameters_v1', 'features': lock['features'],
             'source_model_sha256': digest(source),
             'source_lock_sha256': digest(release / 'snapshot_lock.json'),
             'preprocessing': {'lower': steps['clip'].lower_.tolist(),
                               'upper': steps['clip'].upper_.tolist(),
                               'median': steps['impute'].statistics_.tolist(),
                               'indicator_features': steps['impute'].indicator_.features_.tolist(),
                               'mean': steps['scale'].mean_.tolist(),
                               'scale': steps['scale'].scale_.tolist()}, 'trees': []}
    for item in estimator.estimators_:
        tree = item.tree_
        values = tree.value[:, 0, :]
        model['trees'].append({'left': tree.children_left.tolist(),
                               'right': tree.children_right.tolist(),
                               'feature': tree.feature.tolist(),
                               'threshold': tree.threshold.tolist(),
                               'positive_probability': (values[:, 1] / values.sum(axis=1)).tolist()})
    predict_path = PROJECT / 'reproducibility/competition_predict.py'
    spec = importlib.util.spec_from_file_location('competition_predict', predict_path)
    predict = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict)
    validation = pd.read_csv(PROJECT / 'Account_CS_data/validation.csv')
    reference = pipeline.predict_proba(validation)[:, 1]
    records = validation[lock['features']].to_dict('records')
    # CSV reading represents empty values as NaN; extra IDs/labels never enter features.
    actual = predict.probabilities(records, model)
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
    # Synthetic probes check missingness and infinity handling without using blind data.
    probes = pd.DataFrame([{name: np.nan for name in lock['features']},
                           {name: np.inf for name in lock['features']},
                           {name: -np.inf for name in lock['features']},
                           {name: 0.0 for name in lock['features']}])
    np.testing.assert_allclose(predict.probabilities(probes.to_dict('records'), model),
                               pipeline.predict_proba(probes)[:, 1], rtol=0, atol=1e-12)
    out.mkdir(parents=True)
    model_bytes = (json.dumps(model, separators=(',', ':'), allow_nan=False)+'\n').encode()
    receipt = {'role': 'Competition interface adapter for the unchanged original frozen forest',
               'source_model_sha256': digest(source), 'source_lock_sha256': model['source_lock_sha256'],
               'validation_rows': len(validation), 'validation_max_abs_score_difference': float(np.max(np.abs(actual-reference))),
               'synthetic_missingness_probes_passed': True, 'model_fitting_performed': False,
               'blind_features_or_outcomes_opened': False, 'external_upload_performed': False,
               'server_runtime_verified': False,
               'runtime_note': 'Portable CSV/JSON/NumPy inference avoids sklearn pickle-version dependencies; exact live server execution remains unverified.',
               'public_instructions_checked': '2026-11-24; https://cs330.renzhitech.com/instructions',
               'scoring': 'Probability ranking for AP; no project cutoff is applied or changed.',
               'file_sha256': {'predict.py': digest(predict_path), 'model.json': hashlib.sha256(model_bytes).hexdigest()}}
    target = out / 'Original_Forest_Submission.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(predict_path, 'predict.py')
        archive.writestr('model.json', model_bytes)
        archive.writestr('artifact_receipt.json', json.dumps(receipt, indent=2)+'\n')
    receipt['zip_sha256'] = digest(target)
    (out / 'Adapter_Verification.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    export(args.out)
