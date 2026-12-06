"""Freeze and score the existing retrospective snapshot experiment.

This is an additional, explicitly scoped workflow. It does not change or bypass
the original forecast workflow's approvals, artifacts or t-1 implementation.
It does not certify missing readings, historical availability or team defense.

Stages: freeze -> predict -> record actual submission -> genuine reveal.
Never tune models or thresholds after blind prediction. Never overwrite evidence.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys


def sha(path):
    """Identify file contents, so later edits cannot silently change evidence."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """Exclusive creation preserves any earlier freeze or prediction record."""
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def load_release(release):
    """Verify the lock BEFORE importing models or opening blind observations."""
    release = Path(release).resolve()
    manifest = json.loads((release/'snapshot_lock.json').read_text())
    if manifest.get('state') != 'LOCKED_RETROSPECTIVE_SNAPSHOT':
        raise ValueError('Not a locked snapshot experiment')
    for name, expected in manifest['file_hashes'].items():
        if sha(release/name) != expected:
            raise ValueError('Locked artifact changed: '+name)
    # Pickled transformers refer to this module name. Load the exact copied code,
    # rather than whichever risk_workflow happens to be on the caller's path.
    spec = importlib.util.spec_from_file_location('risk_workflow', release/'risk_workflow.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['risk_workflow'] = module
    spec.loader.exec_module(module)
    return manifest, module


def freeze(project, release):
    """Lock the pre-existing fitted models, without refitting or reading blind data."""
    project, release = Path(project).resolve(), Path(release).resolve()
    if release.exists():
        raise ValueError('Release already exists; do not replace a prior lock')
    if any(release == project/p or project/p in release.parents for p in ['read-only','Account_CS_data']):
        raise ValueError('Protected source directory')
    source = project/'artifacts/m5_development'
    original = json.loads((source/'development_manifest.json').read_text())
    for name, expected in original['source_hashes'].items():
        if sha(project/'Account_CS_data'/name) != expected:
            raise ValueError('Development inputs changed: '+name)
    for model in ['model1','model2']:
        if sha(source/(model+'.joblib')) != original['models'][model]['model_sha256']:
            raise ValueError('Original model changed: '+model)
    release.mkdir(parents=True)
    for model in ['model1','model2']:
        shutil.copy2(source/(model+'.joblib'),release/(model+'.joblib'))
    for name in ['risk_workflow.py','requirements-continuation.txt']:
        shutil.copy2(project/name,release/name)
    shutil.copy2(source/'development_manifest.json',release/'original_development_manifest.json')
    shutil.copy2(Path(__file__),release/'snapshot_blind_workflow.py')
    lock = dict(state='LOCKED_RETROSPECTIVE_SNAPSHOT',locked_utc=now(),
        authorization='User requested blind-test prediction on November 17, 2026; no teammate/faculty approval invented.',
        target='Supplied AAER_related firm-year affected-period/control association',
        design='As-supplied retrospective snapshot classification; not a future forecast or verified historical deployment.',
        selection='Preserve both existing models, four workshop features, preprocessing and training-selected thresholds. No model selection uses blind data.',
        features=original['features'],models=original['models'],source_hashes=original['source_hashes'],
        threshold_policy='Existing training OOF maximum-F1 rule; logistic 0.19 and forest 0.17. No blind adaptation.',
        known_limitations=['Actual feature versions and historical availability are unverified.',
            'Team formula descriptions conflict with some supplied values; source fields are preserved.',
            'Current validation alert precision is weak; scores do not prove fraud.',
            'Training CV also selected hyperparameters, limiting unbiased OOF threshold evidence.',
            'This artifact lock does not establish completion of all M5 reading/collaboration/timing requirements.'],
        blind_data_read_at_lock=False,
        file_hashes={p.name:sha(p) for p in release.iterdir() if p.is_file()})
    write_json(release/'snapshot_lock.json',lock)
    return lock


def predict(project, release, input_path, output_dir):
    """Generate both models' real blind scores once, preserving IDs and hashes."""
    manifest, _ = load_release(release)  # Must happen before any blind read.
    import joblib
    import numpy as np
    import pandas as pd
    project, release = Path(project).resolve(), Path(release).resolve()
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError('Submission directory exists; refusing to overwrite')
    if any(output_dir == project/p or project/p in output_dir.parents for p in ['read-only','Account_CS_data']):
        raise ValueError('Protected source directory')
    header = pd.read_csv(input_path,nrows=0)
    if 'AAER_related' in header:
        raise ValueError('Blind file contains outcomes; refusing to read data')
    required = ['observation_id','fiscal_year']+manifest['features']
    if not set(required).issubset(header.columns):
        raise ValueError('Blind schema lacks required named fields')
    data = pd.read_csv(input_path,dtype={'observation_id':'string','CIK':'string'})
    if data.empty or data[['observation_id','fiscal_year']].isna().any().any():
        raise ValueError('Empty data or missing observation keys')
    if data.observation_id.duplicated().any() or ('CIK' in data and (data.CIK.isna().any() or data.duplicated(['CIK','fiscal_year']).any())):
        raise ValueError('Duplicate blind observation or firm-year')
    development_ids = set()
    for name in ['train.csv','validation.csv']:
        if sha(project/'Account_CS_data'/name)!=manifest['source_hashes'][name]:
            raise ValueError('Development source changed after lock')
        development_ids.update(pd.read_csv(project/'Account_CS_data'/name,
            usecols=['observation_id'],dtype='string').observation_id)
    if development_ids & set(data.observation_id):
        raise ValueError('Blind observation IDs overlap development data')
    # Faculty blind files may withhold company identifiers. Preserve only supplied IDs.
    result = data[[c for c in ['observation_id','CIK','fiscal_year'] if c in data]].copy()
    for model in ['model1','model2']:
        pipeline = joblib.load(release/(model+'.joblib'))
        score = pipeline.predict_proba(data)[:,1]
        if not np.isfinite(score).all() or ((score<0)|(score>1)).any():
            raise ValueError('Invalid model scores')
        result[model+'_score'] = score
        result[model+'_prediction'] = (score>=manifest['models'][model]['threshold']).astype(int)
    output_dir.mkdir(parents=True)
    result.to_csv(output_dir/'predictions.csv',index=False,mode='x')
    write_json(output_dir/'prediction_receipt.json',dict(created_utc=now(),rows=len(result),
        input_filename=input_path.name,input_sha256=sha(input_path),
        predictions_sha256=sha(output_dir/'predictions.csv'),snapshot_lock_sha256=sha(release/'snapshot_lock.json'),
        threshold_changed=False,models_refitted=False,labels_read=False,
        company_id_available=('CIK' in data),company_overlap_check=('not available: faculty withheld CIK' if 'CIK' not in data else 'observation IDs checked; CIK retained for later case review'),
        status='LOCAL_PREDICTIONS_PRESERVED; NOT externally submitted; performance unknown without genuine reveal labels'))
    return result


def reveal(release, submission, labels_path, output_dir):
    """Evaluate actual revealed labels against preserved predictions; never fit."""
    manifest, module = load_release(release)
    import pandas as pd
    submission, output_dir = Path(submission),Path(output_dir)
    if output_dir.exists():
        raise ValueError('Reveal already exists; preserve original evaluation')
    receipt=json.loads((submission/'prediction_receipt.json').read_text())
    if receipt['predictions_sha256']!=sha(submission/'predictions.csv') or receipt['snapshot_lock_sha256']!=sha(Path(release)/'snapshot_lock.json'):
        raise ValueError('Preserved prediction evidence changed')
    prediction=pd.read_csv(submission/'predictions.csv',dtype={'observation_id':'string','CIK':'string'})
    labels=pd.read_csv(labels_path,dtype={'observation_id':'string'})
    if not {'observation_id','AAER_related'}.issubset(labels.columns):
        raise ValueError('Need genuine observation_id and AAER_related labels')
    if labels.observation_id.isna().any() or labels.observation_id.duplicated().any() or not labels.AAER_related.isin([0,1]).all():
        raise ValueError('Invalid revealed keys or labels')
    if set(labels.observation_id)!=set(prediction.observation_id):
        raise ValueError('Reveal IDs must match the full preserved prediction set')
    data=prediction.merge(labels[['observation_id','AAER_related']],on='observation_id',validate='one_to_one')
    if data.AAER_related.nunique()!=2:
        raise ValueError('Both classes required by this evaluation; AUROC otherwise undefined')
    records=[]
    for model in ['model1','model2']:
        records.append(dict(model=model,**module.metrics(data.AAER_related,data[model+'_score'],manifest['models'][model]['threshold'])))
        data[model+'_case_type']=[('TP' if y else 'FP') if p else ('FN' if y else 'TN') for y,p in zip(data.AAER_related,data[model+'_prediction'])]
    output_dir.mkdir(parents=True)
    pd.DataFrame(records).to_csv(output_dir/'blind_metrics.csv',index=False)
    data.to_csv(output_dir/'blind_case_review.csv',index=False)
    write_json(output_dir/'reveal_receipt.json',dict(created_utc=now(),label_sha256=sha(labels_path),
        prediction_sha256=receipt['predictions_sha256'],models_refitted=False,thresholds_changed=False,
        accounting_explanations='Pending actual case review; case classifications alone do not explain causes.'))
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','predict','reveal'])
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--submission',type=Path)
    args=parser.parse_args()
    if args.stage=='freeze':
        freeze(args.project,args.release);print('Locked retrospective snapshot artifacts; blind data not read.')
    elif args.stage=='predict':
        if args.input is None or args.out is None:parser.error('predict requires --input and --out')
        data=predict(args.project,args.release,args.input,args.out);print('Preserved real blind predictions:',len(data))
    else:
        if args.input is None or args.out is None or args.submission is None:parser.error('reveal requires --input genuine labels, --submission and --out')
        print(reveal(args.release,args.submission,args.input,args.out))
