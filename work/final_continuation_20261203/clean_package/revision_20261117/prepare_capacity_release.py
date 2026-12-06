"""Preserve a separately named pre-reveal threshold revision of existing models.

No old lock or prediction is overwritten. Thresholds come from training OOF
scores under a predeclared 10% alert-budget scenario, not blind outcomes. The
scenario is an engineering choice, not a documented instructor requirement.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import pandas as pd


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(project,evidence,release):
    project,evidence,release=Path(project).resolve(),Path(evidence).resolve(),Path(release).resolve()
    if release.exists():raise ValueError('Preserve previous release; use a new destination')
    if any(release==project/n or project/n in release.parents for n in ['read-only','Account_CS_data']):
        raise ValueError('Protected source folder')
    source=project/'completion_m4_m7/snapshot_release_v2'
    lock=json.loads((source/'snapshot_lock.json').read_text())
    for name,expected in lock['file_hashes'].items():
        if sha(source/name)!=expected:raise ValueError('Earlier lock changed: '+name)
    rows=pd.read_csv(evidence/'review_policy_comparison.csv')
    rows=rows.loc[rows.policy.eq('fixed training OOF 90th percentile')].set_index('model')
    if set(rows.index)!=set(['model1','model2']):raise ValueError('Need both training-derived thresholds')
    release.mkdir(parents=True)
    for name in lock['file_hashes']:shutil.copy2(source/name,release/name)
    prior_hash=sha(source/'snapshot_lock.json')
    for name in ['model1','model2']:
        lock['models'][name]['threshold']=float(rows.loc[name,'threshold'])
        lock['models'][name]['threshold_rule']='Fixed 90th percentile of training OOF scores using existing training-selected model settings'
    lock.update(locked_utc=datetime.now(timezone.utc).isoformat(),
        authorization='User requested implementation after audit; no team/instructor policy agreement inferred.',
        selection='Original four-feature fitted models retained. New engineered features did not improve validation ranking. Threshold-only revision under a declared 10% training alert-budget scenario.',
        threshold_policy='Training-derived scalar thresholds; future alert share may differ from 10%. Scenario is not a measured business cost optimum.',
        earlier_lock_sha256=prior_hash,prior_blind_predictions_preserved=True,prior_blind_scores_exist=True,
        blind_data_read_at_lock=True,outcome_labels_read=False,
        revision_basis='Training OOF scores only; no blind outcome feedback. Validation exposes workload/recall tradeoff. Earlier blind scoring is disclosed, so this is a pre-reveal revision rather than a pristine first lock.',
        full_M5_complete=False)
    lock['file_hashes']={name:sha(release/name) for name in lock['file_hashes']}
    (release/'snapshot_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    return release


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True);p.add_argument('--evidence',required=True);p.add_argument('--release',required=True);p.add_argument('--predict-input');p.add_argument('--prediction-out')
    args=p.parse_args();release=prepare(args.project,args.evidence,args.release)
    if args.predict_input:
        if not args.prediction_out:p.error('Provide --prediction-out')
        import importlib.util
        spec=importlib.util.spec_from_file_location('locked_scoring',release/'snapshot_blind_workflow.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result=module.predict(args.project,release,args.predict_input,args.prediction_out)
        print('Separately preserved revised predictions:',len(result))
