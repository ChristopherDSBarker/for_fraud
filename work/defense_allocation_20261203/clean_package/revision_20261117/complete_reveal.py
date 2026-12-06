"""Adapt genuine faculty labels, then call the already-frozen reveal evaluator.

This module never fits models or changes a threshold. It accepts an explicitly
named outcome column (e.g. --label-column y), preserving the original file/hash.
No label source is supplied by this script. Synthetic tests are not real results.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_labels(source,expected_ids,id_column='observation_id',label_column='AAER_related'):
    """Map column names only; require complete unique IDs and genuine binary values.

    Unknowns, partial overlap and duplicate IDs stop evaluation. The function
    does not assume a population size, match on company names or fill missing Y.
    """
    source=Path(source)
    frame=pd.read_csv(source,dtype={id_column:'string'})
    if id_column not in frame or label_column not in frame:
        raise ValueError('Specify the actual faculty ID and outcome columns')
    if frame[id_column].isna().any() or frame[id_column].duplicated().any():
        raise ValueError('Revealed IDs must be nonmissing and unique')
    expected=pd.Index(expected_ids).astype('string')
    if expected.has_duplicates or set(frame[id_column])!=set(expected):
        raise ValueError('Revealed IDs must match the complete preserved prediction set')
    values=pd.to_numeric(frame[label_column],errors='raise')
    if values.isna().any() or not values.isin([0,1]).all():
        raise ValueError('Unknown or invalid labels cannot be converted to zero')
    return pd.DataFrame({'observation_id':frame[id_column],'AAER_related':values.astype(int)})


def verify_prediction_set(release,submission):
    """Check the immutable lock and every preserved decision before label import."""
    release,submission=Path(release),Path(submission)
    lock=json.loads((release/'snapshot_lock.json').read_text())
    if lock.get('state')!='LOCKED_RETROSPECTIVE_SNAPSHOT':
        raise ValueError('Release is not a locked snapshot')
    receipt=json.loads((submission/'prediction_receipt.json').read_text())
    if receipt['snapshot_lock_sha256']!=sha(release/'snapshot_lock.json'):
        raise ValueError('Lock hash does not match preserved receipt')
    for name,expected in lock['file_hashes'].items():
        if sha(release/name)!=expected:
            raise ValueError('Locked file changed: '+name)
    if receipt['predictions_sha256']!=sha(submission/'predictions.csv'):
        raise ValueError('Preserved predictions changed')
    data=pd.read_csv(submission/'predictions.csv',dtype={'observation_id':'string'})
    if len(data)!=receipt['rows'] or data.observation_id.isna().any() or data.observation_id.duplicated().any():
        raise ValueError('Prediction row count or IDs invalid')
    for model in ['model1','model2']:
        score=data[model+'_score'].to_numpy()
        if not np.isfinite(score).all() or ((score<0)|(score>1)).any():
            raise ValueError('Invalid preserved score')
        expected=(score>=lock['models'][model]['threshold']).astype(int)
        if not np.array_equal(expected,data[model+'_prediction'].to_numpy()):
            raise ValueError('Preserved decisions do not match their frozen cutoff')
    return lock,receipt,data


def descriptive_case_notes(row):
    """Return observed patterns plus unverified mechanisms/alternatives, not causes."""
    if not any(name in row for name in ['accounts_receivable','roa','asset_growth','accruals']):
        return ('financial context not supplied','no accounting mechanism inferred','requires actual source values and Accounting review')
    patterns=[];mechanisms=[];alternatives=[]
    if 'accounts_receivable' in row and pd.isna(row['accounts_receivable']):
        patterns.append('receivables missing')
        mechanisms.append('missing financial evidence may reduce signal or shift the fitted missingness pattern')
        alternatives.append('unreported tags or normal reporting structure')
    roa=row.get('roa',np.nan)
    if pd.notna(roa) and roa<0:
        patterns.append('supplied ROA below zero')
        mechanisms.append('profitability pressure is a hypothesis under the supplied field meaning')
        alternatives.append('ordinary losses, investment cycle or unresolved ratio convention')
    growth=row.get('asset_growth',np.nan)
    if pd.notna(growth) and growth>.5:
        patterns.append('supplied asset growth above 0.5')
        mechanisms.append('rapid expansion may add financing or recognition pressure')
        alternatives.append('acquisition, ordinary investment or small prior denominator')
    accruals=row.get('accruals',np.nan)
    if pd.notna(accruals) and accruals>0:
        patterns.append('supplied accruals positive')
        mechanisms.append('noncash earnings could merit review if the signed definition applies')
        alternatives.append('normal working-capital timing or unresolved scaling')
    return ('; '.join(patterns) or 'no selected descriptive flag',
            '; '.join(mechanisms) or 'possible mismatch between learned financial patterns and supplied label',
            '; '.join(alternatives) or 'legitimate financial profile, source measurement or label uncertainty')


def run(release,submission,labels,out,features=None,id_column='observation_id',label_column='AAER_related'):
    """Run real reveal once, preserving provenance and using the frozen evaluator.

    Optional raw features supply case context only; they must hash-match the input
    that generated predictions. CIs are not automatic: withheld CIK prevents a
    defensible firm-cluster bootstrap without a genuine identity mapping.
    """
    release,submission,labels,out=map(lambda p:Path(p).resolve(),[release,submission,labels,out])
    if out.exists():
        raise ValueError('Output already exists; do not overwrite an earlier reveal')
    if release==out or release in out.parents or submission==out or submission in out.parents:
        raise ValueError('Keep reveal output separate from locked artifacts and preserved submission')
    if any(part in ['read-only','Account_CS_data'] for part in out.parts):
        raise ValueError('Do not write derived results into a source directory')
    lock,receipt,predictions=verify_prediction_set(release,submission)
    normalized=normalize_labels(labels,predictions.observation_id,id_column,label_column)
    if normalized.AAER_related.nunique()!=2:
        raise ValueError('The frozen evaluator needs both classes for AUROC; do not fabricate a class')
    context=None
    if features is not None:
        features=Path(features).resolve()
        if sha(features)!=receipt['input_sha256']:
            raise ValueError('Case features differ from the preserved prediction input')
        context=pd.read_csv(features,dtype={'observation_id':'string'})
        if context.observation_id.duplicated().any() or set(context.observation_id)!=set(predictions.observation_id):
            raise ValueError('Case feature IDs do not match predictions')
    # Import the exact evaluator copied with the release. It performs no fitting.
    driver_path=release/'snapshot_blind_workflow.py'
    spec=importlib.util.spec_from_file_location('frozen_reveal_driver',driver_path)
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    out.mkdir(parents=True)
    normalized_path=out/'labels_normalized.csv';normalized.to_csv(normalized_path,index=False,mode='x')
    driver.reveal(release,submission,normalized_path,out/'frozen_evaluation')
    metrics=pd.read_csv(out/'frozen_evaluation/blind_metrics.csv')
    metrics.to_csv(out/'blind_metrics.csv',index=False)
    cases=pd.read_csv(out/'frozen_evaluation/blind_case_review.csv',dtype={'observation_id':'string'})
    if context is not None:
        names=[c for c in ['observation_id','accounts_receivable','asset_growth','roa','accruals','revenue','net_income','operating_cash_flow','total_assets'] if c in context]
        cases=cases.merge(context[names],on='observation_id',validate='one_to_one')
    # A missing case type is reported as absent, never filled with an invented case.
    representatives=[];availability=[]
    for model in ['model1','model2']:
        for kind in ['TP','TN','FP','FN']:
            group=cases.loc[cases[model+'_case_type'].eq(kind)].sort_values('observation_id')
            availability.append({'model':model,'case_type':kind,'count':len(group),
                'status':'representative available' if len(group) else 'no such case at the frozen cutoff; do not invent one'})
            if not len(group):continue
            row=group.iloc[0].to_dict();pattern,mechanism,alternative=descriptive_case_notes(row)
            row.update(model=model,case_type=kind,observed_pattern=pattern,
                possible_mechanism=mechanism,legitimate_alternative=alternative,
                interpretation_status='Unverified hypotheses for actual Accounting review; not case facts or a fraud verdict',
                evidence_scope='Supplied observation values; company identity and independent case facts are withheld')
            representatives.append(row)
    pd.DataFrame(representatives).to_csv(out/'representative_cases_for_accounting_review.csv',index=False)
    pd.DataFrame(availability).to_csv(out/'case_type_availability.csv',index=False)
    # Re-check after evaluation to substantiate the no-refit/no-threshold-change claim.
    verify_prediction_set(release,submission)
    proof=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        original_labels_sha256=sha(labels),original_label_column=label_column,original_id_column=id_column,
        normalized_labels_sha256=sha(normalized_path),rows=len(normalized),
        snapshot_lock_sha256=sha(release/'snapshot_lock.json'),predictions_sha256=receipt['predictions_sha256'],
        applied_cutoffs={m:lock['models'][m]['threshold'] for m in ['model1','model2']},
        model_refitted=False,cutoffs_changed=False,identity_scope='observation IDs only unless faculty supplies a genuine firm mapping',
        accounting_review_complete=False,external_submission_inferred=False,
        confidence_intervals='Not computed; firm dependence cannot be addressed with withheld identities')
    (out/'evaluation_proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['release','submission','labels','out']:p.add_argument('--'+name,required=True)
    p.add_argument('--features');p.add_argument('--id-column',default='observation_id');p.add_argument('--label-column',default='AAER_related')
    a=p.parse_args();print(json.dumps(run(a.release,a.submission,a.labels,a.out,a.features,a.id_column,a.label_column),indent=2))
