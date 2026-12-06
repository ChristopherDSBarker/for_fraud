"""M4-M7 continuation. No writes to source data, read-only materials, or M1-M3."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '2')
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
LABEL = 'AAER_related'
# Only these four named fields enter the retained model; IDs and Y are excluded.
FEATURES = ['accounts_receivable', 'asset_growth', 'roa', 'accruals']
IDENTIFIERS = ['observation_id', 'CIK', 'ticker', 'company_name']
CONTEXT = ['fiscal_year', 'industry', 'industry_description']

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + '\n')

def config():
    return json.loads((ROOT / 'continuation_config.json').read_text())

def assert_safe_output(path):
    """Reject output paths that would write into original data or team references."""
    p = Path(path).resolve()
    protected = [ROOT / 'read-only', ROOT / 'Account_CS_data']
    if any(p == x.resolve() or x.resolve() in p.parents for x in protected):
        raise ValueError('Output cannot be inside protected reference/data folders')

def load_development():
    """Read supplied train/validation data; reject invalid labels and company overlap."""
    frames = []
    for filename in ['train.csv', 'validation.csv']:
        d = pd.read_csv(ROOT / 'Account_CS_data' / filename, dtype={'CIK': 'string'})
        required = set(FEATURES + [LABEL, 'observation_id', 'CIK', 'fiscal_year'])
        if not required.issubset(d.columns):
            raise ValueError(f'{filename}: missing {sorted(required - set(d.columns))}')
        if d[['observation_id', 'CIK', 'fiscal_year', LABEL]].isna().any().any():
            raise ValueError(f'{filename}: null identifier/year/label')
        if not d[LABEL].isin([0, 1]).all():
            raise ValueError(f'{filename}: invalid label')
        if d.observation_id.duplicated().any() or d.duplicated(['CIK', 'fiscal_year']).any():
            raise ValueError(f'{filename}: duplicate observation or firm-year')
        frames.append(d)
    train, validation = frames
    if set(train.CIK) & set(validation.CIK):
        raise ValueError('Development protocol requires firm-disjoint supplied train/validation')
    if set(train.observation_id) & set(validation.observation_id):
        raise ValueError('Observation overlap')
    return train, validation

class NamedFeatures(BaseEstimator, TransformerMixin):
    """Strict name-based selection; ignores extra metadata without learning from it."""
    def __init__(self, features=None):
        self.features = features

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any():
            raise ValueError('Expected DataFrame with unique columns')
        names = FEATURES if self.features is None else self.features
        missing = set(names) - set(X.columns)
        if missing:
            raise ValueError(f'Missing selected columns: {sorted(missing)}')
        selected = X.loc[:, names].copy()
        if not all(pd.api.types.is_numeric_dtype(selected[c]) for c in names):
            raise ValueError('Selected fields must be numeric; source strings require review')
        return selected.replace([np.inf, -np.inf], np.nan).astype(float)

class TrainingWinsorizer(BaseEstimator, TransformerMixin):
    """Learn extreme-value bounds from the fit partition only, then reuse them."""
    def __init__(self, lower=.01, upper=.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        a = np.asarray(X, dtype=float)
        if np.isnan(a).all(axis=0).any():
            raise ValueError('A selected field is all-missing in the fit partition')
        self.lower_ = np.nanquantile(a, self.lower, axis=0)
        self.upper_ = np.nanquantile(a, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

def build_pipeline(kind):
    """Construct model1 (logistic) or model2 (forest) with fold-fitted preprocessing."""
    model = (LogisticRegression(penalty='l2', solver='liblinear', max_iter=3000, random_state=42)
             if kind == 'model1' else
             RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1))
    # Pipeline fitting learns clipping, imputation and scaling inside each CV fit.
    return Pipeline([('select', NamedFeatures(FEATURES)),
                     ('clip', TrainingWinsorizer()),
                     ('impute', SimpleImputer(strategy='median', add_indicator=True)),
                     ('scale', StandardScaler()), ('model', model)])

def materialize_folds(train):
    """Return shared (fit-row, held-out-row) indices, keeping each company together."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(train, train[LABEL], groups=train.CIK))
    for a, b in folds:
        if set(train.iloc[a].CIK) & set(train.iloc[b].CIK):
            raise AssertionError('Firm overlap in cross-validation')
        if train.iloc[a][LABEL].nunique() != 2 or train.iloc[b][LABEL].nunique() != 2:
            raise ValueError('A fold lacks both classes')
    return folds

def exact_lag1(frame):
    """Explicit same-company t-1 lookup. Missing history stays missing, never filled."""
    if frame.duplicated(['CIK','fiscal_year']).any():
        raise ValueError('Lag source must have unique firm-years')
    source=frame[['CIK','fiscal_year','observation_id']+FEATURES].rename(
        columns={'fiscal_year':'source_year','observation_id':'source_observation_id'})
    source['fiscal_year']=source.source_year+1
    return frame[['observation_id','CIK','fiscal_year',LABEL]].merge(
        source,on=['CIK','fiscal_year'],how='left',validate='one_to_one')

def metrics(y, scores, threshold):
    """Evaluate fixed-cutoff predictions and score rankings against supplied binary labels."""
    prediction = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    base = float(np.mean(y))
    k = max(1, int(np.ceil(.1 * len(y))))
    order = np.argsort(-np.asarray(scores), kind='stable')[:k]
    return dict(n=int(len(y)), base_rate=base,
                average_precision=float(average_precision_score(y, scores)),
                auroc=float(roc_auc_score(y, scores)),
                precision=float(precision_score(y, prediction, zero_division=0)),
                recall=float(recall_score(y, prediction, zero_division=0)),
                f1=float(f1_score(y, prediction, zero_division=0)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                threshold=float(threshold),
                top_decile_lift=float(np.asarray(y)[order].mean() / base) if base else None)

def choose_threshold(y, scores):
    # Declared before validation evaluation. Same rule, potentially different values.
    """Choose a cutoff from training OOF scores, without using validation outcomes."""
    candidates = np.linspace(.05, .95, 91)
    values = [(f1_score(y, np.asarray(scores) >= t, zero_division=0), t) for t in candidates]
    return float(max(values)[1])  # Exact ties prefer fewer alerts / higher threshold.

def audit():
    """Write development-data profiles and timing diagnostics; do not adopt a lag silently."""
    train, validation = load_development()
    target = ROOT / 'artifacts' / 'm4'
    target.mkdir(parents=True, exist_ok=True)
    sources = {f: sha(ROOT / 'Account_CS_data' / f) for f in ['train.csv', 'validation.csv', 'sec_filing_reference.csv']}
    summaries, profiles, lag_coverage = [], [], []
    for name, d in [('train', train), ('validation', validation)]:
        summaries.append(dict(split=name, rows=len(d), firms=int(d.CIK.nunique()),
            first_year=int(d.fiscal_year.min()), last_year=int(d.fiscal_year.max()),
            positives=int(d[LABEL].sum()), base_rate=float(d[LABEL].mean()),
            duplicate_firm_years=int(d.duplicated(['CIK', 'fiscal_year']).sum())))
        for c in d.columns:
            row = dict(split=name, column=c, dtype=str(d[c].dtype),
                       missing_n=int(d[c].isna().sum()), missing_pct=float(100 * d[c].isna().mean()),
                       selected=c in FEATURES)
            if c in FEATURES:
                v = d[c].replace([np.inf, -np.inf], np.nan)
                row.update(min=float(v.min()), median=float(v.median()), max=float(v.max()),
                           infinite_n=int(np.isinf(d[c]).sum()))
            profiles.append(row)
        # Diagnostic only: no lagged feature set is silently adopted.
        keys = set(zip(d.CIK, d.fiscal_year))
        mask = pd.Series([(c, y - 1) in keys for c, y in zip(d.CIK, d.fiscal_year)], index=d.index)
        lag_coverage.append(dict(split=name, policy='exact t-1 present in this split; not a PIT proof',
            eligible_rows=int(mask.sum()), no_history_rows=int((~mask).sum()),
            eligible_positives=int(d.loc[mask, LABEL].sum()),
            eligible_base_rate=float(d.loc[mask, LABEL].mean()) if mask.any() else None))
    all_dev = pd.concat([train, validation], ignore_index=True)
    reference = pd.read_csv(ROOT / 'Account_CS_data/sec_filing_reference.csv', dtype={'CIK': 'string'})
    reference = reference[reference.observation_id.isin(all_dev.observation_id)].copy()
    if reference.observation_id.duplicated().any():
        raise ValueError('Duplicate reference ID')
    joined = all_dev[['observation_id','CIK','fiscal_year']].merge(reference,
        on='observation_id', how='left', validate='one_to_one', suffixes=('', '_reference'), indicator=True)
    if not joined['_merge'].eq('both').all():
        raise ValueError('Missing development reference')
    if not joined.CIK.eq(joined.CIK_reference).all() or not joined.fiscal_year.eq(joined.fiscal_year_reference).all():
        raise ValueError('Reference key mismatch')
    joined['filing_date'] = pd.to_datetime(joined.filing_date, errors='coerce')
    if joined.filing_date.isna().any():
        raise ValueError('Unparseable filing date')
    joined['calendar_year_lag'] = joined.filing_date.dt.year - joined.fiscal_year
    joined[['observation_id','CIK','fiscal_year','filing_date','form','calendar_year_lag']].to_csv(target/'filing_availability.csv',index=False)
    relative_date_failures={}
    for name,d in [('train',train),('validation',validation)]:
        lagged=exact_lag1(d)
        dates=joined[['observation_id','filing_date']]
        lagged=lagged.merge(dates.rename(columns={'filing_date':'target_reference_filing_date'}),
            on='observation_id',how='left',validate='one_to_one')
        lagged=lagged.merge(dates.rename(columns={'observation_id':'source_observation_id',
            'filing_date':'source_reference_filing_date'}),on='source_observation_id',how='left',validate='many_to_one')
        lagged['has_exact_lag1']=lagged.source_observation_id.notna()
        lagged['source_later_than_target_reference']=lagged.has_exact_lag1 & (
            lagged.source_reference_filing_date>lagged.target_reference_filing_date)
        lagged['relative_date_order_ok']=lagged.has_exact_lag1 & ~lagged.source_later_than_target_reference
        lagged['actual_prediction_cutoff_verified']=False
        relative_date_failures[name]=int(lagged.source_later_than_target_reference.sum())
        lagged.to_csv(target/f'{name}_lag1_candidate_inputs.csv',index=False)
    folds = materialize_folds(train)
    assignments = np.zeros(len(train),dtype=int)
    for i, (_, hold) in enumerate(folds):
        assignments[hold] = i + 1
    train[['observation_id','CIK','fiscal_year']].assign(cv_fold=assignments).to_csv(target/'cv_folds.csv',index=False)
    pd.DataFrame(summaries).to_csv(target/'split_audit.csv',index=False)
    pd.DataFrame(profiles).to_csv(target/'field_audit.csv',index=False)
    pd.DataFrame(lag_coverage).to_csv(target/'lag_history_coverage.csv',index=False)
    suspicious = [c for c in train if any(x in c.lower() for x in ['restated','aaer_date','reveal','investigation','8k','future'])]
    summary = dict(created_utc=utcnow(), state='engineering_audit_complete_timing_unverified',
        rubric_status='PARTIAL: structural audit executed; historical timing/provenance pending',
        source_hashes=sources, selected_features=FEATURES, selection_source='Workshop photos; preliminary KEEP #10 #25 #32 #39',
        splits=summaries, train_validation_firm_overlap=0,
        calendar_years_overlap=sorted(set(train.fiscal_year)&set(validation.fiscal_year)),
        validation_interpretation='Unseen companies from overlapping calendar years; NOT an out-of-time estimate',
        lag_history_coverage=lag_coverage, post_event_name_flags=suspicious,
        source_later_than_target_reference=relative_date_failures,
        filing_forms=joined.form.value_counts().to_dict(),
        open_items=['Exact faculty affected-year/inclusion rules and control matching',
                    'Feature definitions, units, annual/quarterly aggregation and source versions',
                    'Prediction timestamp, horizon and per-feature availability cutoff',
                    'Label public-discovery dates for historical training simulation',
                    'Approval of final features, timing protocol and threshold cost objective'],
        blind_data_read=False)
    write_json(target/'audit_summary.json',summary)
    write_json(ROOT/'artifacts/candidate_features.json',dict(status='PRELIMINARY',features=FEATURES,source=summary['selection_source']))
    print('M4 audit executed; historical availability remains unverified.')
    return summary

def develop():
    """Tune both models on development data and save validation evidence, not a blind release."""
    if not (ROOT/'artifacts/m4/audit_summary.json').exists():
        audit()
    train, validation = load_development()
    a = json.loads((ROOT/'artifacts/m4/audit_summary.json').read_text())
    for f in ['train.csv','validation.csv']:
        if sha(ROOT/'Account_CS_data'/f) != a['source_hashes'][f]:
            raise ValueError('Inputs changed since audit; rerun M4 before development')
    out = ROOT/'artifacts/m5_development'
    out.mkdir(parents=True,exist_ok=True)
    folds = materialize_folds(train)
    rows, selected = [], {}
    holdout = validation[['observation_id','CIK','fiscal_year',LABEL]].copy()
    with threadpool_limits(limits=1):
        for kind in ['model1','model2']:
            pipeline = build_pipeline(kind)
            if kind == 'model1':
                search = GridSearchCV(pipeline, {'model__C':[.01,.1,1.,10.,100.],
                    'model__class_weight':[None,'balanced']},cv=folds,scoring='average_precision',n_jobs=1,refit=True,error_score='raise')
            else:
                search = RandomizedSearchCV(pipeline,{
                    'model__max_depth':[3,6,None], 'model__min_samples_leaf':[2,5,10],
                    'model__max_features':['sqrt',1.], 'model__class_weight':[None,'balanced_subsample']},
                    n_iter=12,random_state=42,cv=folds,scoring='average_precision',n_jobs=1,refit=True,error_score='raise')
            search.fit(train,train[LABEL])
            pd.DataFrame(search.cv_results_).to_csv(out/f'{kind}_search.csv',index=False)
            candidate=search.best_estimator_
            oof=cross_val_predict(candidate,train,train[LABEL],cv=folds,method='predict_proba',n_jobs=1)[:,1]
            threshold=choose_threshold(train[LABEL],oof)
            scores=candidate.predict_proba(validation)[:,1]
            row=metrics(validation[LABEL],scores,threshold)
            row.update(model=kind,cv_average_precision=float(search.best_score_))
            rows.append(row)
            joblib.dump(candidate,out/f'{kind}.joblib')
            selected[kind]=dict(best_params=search.best_params_,threshold=threshold,
                threshold_rule='Maximize training OOF F1 on 0.05..0.95 grid; exact ties higher threshold',
                threshold_limitation='Hyperparameters were selected on the same training CV; OOF threshold evidence is development-only, not an unbiased performance estimate',
                model_sha256=sha(out/f'{kind}.joblib'))
            holdout[f'{kind}_score']=scores
            holdout[f'{kind}_yhat']=(scores>=threshold).astype(int)
            print(kind,'validation AP',round(row['average_precision'],4),'F1',round(row['f1'],4),flush=True)
    pd.DataFrame(rows).to_csv(out/'validation_metrics.csv',index=False)
    holdout.to_csv(out/'validation_predictions.csv',index=False)
    plan=dict(state='DEVELOPMENT_ONLY_NOT_FROZEN',created_utc=utcnow(),features=FEATURES,
        mode='Retrospective as-supplied feature snapshot; not a t-1 forecast or verified real-time system',
        primary_metric='average_precision',folds='5-fold StratifiedGroupKFold, shuffle=True, seed=42; grouped by CIK',
        preprocessing='Named selection -> training quantile clipping (.01,.99) -> median imputation plus missing indicators -> training StandardScaler',
        models=selected,source_hashes=a['source_hashes'],validation_metrics=rows,
        no_blind_data_read=True,freeze_gate='release_approvals.json evidence required')
    write_json(out/'development_manifest.json',plan)
    return plan

def freeze_failures(approvals, root=None):
    """List unmet legacy local safeguards; these flags are not additional PDF requirements."""
    root=ROOT if root is None else Path(root)
    required=['feature_strategy','label_and_affected_year_rules','prediction_cutoff_and_horizon',
              'source_versions_and_definitions','validation_interpretation','threshold_policy',
              'research_and_extension_readings','team_authorization']
    failures=[]
    for key in required:
        entry=approvals.get(key,{})
        evidence=entry.get('evidence_file')
        if entry.get('confirmed') is not True or not entry.get('decision') or not evidence:
            failures.append(key+': needs confirmed decision and evidence_file')
        elif not (Path(root)/evidence).is_file():
            failures.append(key+': evidence file missing')
    return failures

def freeze(allow_unapproved=False):
    """Create a new locked release under the legacy safeguards; never alter an existing lock."""
    approvals=json.loads((ROOT/'release_approvals.json').read_text())
    failures=freeze_failures(approvals)
    if failures and not allow_unapproved:
        raise ValueError('Unconfirmed local records; use --allow-unapproved to record them without asserting approval.\n'+'\n'.join(failures))
    if failures:
        import warnings
        warnings.warn('Historical confirmation records remain unconfirmed; no approval is asserted. ' + '; '.join(failures), RuntimeWarning)
    dev=ROOT/'artifacts/m5_development'
    manifest=json.loads((dev/'development_manifest.json').read_text())
    if manifest.get('mode','').startswith('Retrospective as-supplied'):
        raise ValueError('This development experiment does not implement the requested t-1 production design. Resolve timing and rerun the approved design before freeze.')
    for filename,expected in manifest['source_hashes'].items():
        if sha(ROOT/'Account_CS_data'/filename)!=expected:
            raise ValueError('Source changed since development: '+filename)
    for kind in ['model1','model2']:
        if sha(dev/f'{kind}.joblib')!=manifest['models'][kind]['model_sha256']:
            raise ValueError('Development pipeline changed')
    target=ROOT/'artifacts/frozen'
    target.mkdir(exist_ok=False)
    import shutil
    for kind in ['model1','model2']:
        shutil.copy2(dev/f'{kind}.joblib',target/f'{kind}.joblib')
    shutil.copy2(ROOT/'requirements-continuation.txt',target/'requirements.txt')
    shutil.copy2(ROOT/'risk_workflow.py',target/'risk_workflow.py')
    manifest.update(state='FROZEN',frozen_utc=utcnow(),human_confirmations=approvals,
                    module_sha256=sha(target/'risk_workflow.py'),
                    confirmation_record={'override_requested':bool(allow_unapproved),
                                         'unconfirmed_items':failures,
                                         'approval_asserted':not bool(failures)})
    write_json(target/'features.json',FEATURES)
    manifest['file_hashes']={p.name:sha(p) for p in target.iterdir() if p.is_file()}
    manifest['evidence_hashes']={key:sha(ROOT/value['evidence_file']) for key,value in approvals.items()
                                 if value.get('evidence_file') and (ROOT/value['evidence_file']).is_file()}
    write_json(target/'freeze_manifest.json',manifest)
    print('Created frozen artifact set; never modify it after blind submission.')

def frozen_manifest():
    """Load the legacy locked manifest and verify its artifact fingerprints."""
    path=ROOT/'artifacts/frozen/freeze_manifest.json'
    if not path.exists():
        raise ValueError('No frozen manifest. Blind prediction is blocked until M5 freeze.')
    m=json.loads(path.read_text())
    if m.get('state')!='FROZEN':
        raise ValueError('Manifest is not frozen')
    for name,expected in m['file_hashes'].items():
        if sha(path.parent/name)!=expected:
            raise ValueError('Frozen artifact hash mismatch: '+name)
    if sha(ROOT/'risk_workflow.py')!=m['module_sha256']:
        raise ValueError('Workflow module changed since freeze')
    return m

def predict_blind(input_path,output_path):
    """Apply a verified legacy release and preserve scores; this does not submit them."""
    m=frozen_manifest()  # Deliberately before reading any blind observations.
    input_path,output_path=Path(input_path),Path(output_path)
    assert_safe_output(output_path)
    if output_path.exists() or output_path.with_suffix('.manifest.json').exists():
        raise ValueError('Refusing to overwrite predictions or submission evidence')
    header=pd.read_csv(input_path,nrows=0)
    if LABEL in header.columns:
        raise ValueError('Blind input has outcome column; refusing to read its data')
    d=pd.read_csv(input_path,dtype={'CIK':'string'})
    if d[['observation_id','CIK']].isna().any().any() or d.observation_id.duplicated().any():
        raise ValueError('Invalid blind keys')
    seen=set(pd.read_csv(ROOT/'Account_CS_data/train.csv',usecols=['observation_id']).observation_id)
    seen |= set(pd.read_csv(ROOT/'Account_CS_data/validation.csv',usecols=['observation_id']).observation_id)
    if set(d.observation_id)&seen:
        raise ValueError('Blind observations overlap development IDs')
    prediction=d[['observation_id','CIK']].copy()
    for kind in ['model1','model2']:
        pipeline=joblib.load(ROOT/'artifacts/frozen'/f'{kind}.joblib')
        score=pipeline.predict_proba(d)[:,1]
        prediction[f'{kind}_score']=score
        prediction[f'{kind}_yhat']=(score>=m['models'][kind]['threshold']).astype(int)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    prediction.to_csv(output_path,index=False,mode='x')
    write_json(output_path.with_suffix('.manifest.json'),dict(created_utc=utcnow(),
        input_sha256=sha(input_path),predictions_sha256=sha(output_path),rows=len(prediction),
        freeze_manifest_sha256=sha(ROOT/'artifacts/frozen/freeze_manifest.json'),
        submission_status='LOCAL_ONLY; instructor/teammate receipt must be recorded separately'))
    print('Predictions preserved with local hash/timestamp; external submission is not asserted.')

def evaluate_reveal(pred_path,label_path,bootstrap_replicates=1000):
    """Evaluate supplied revealed labels against saved predictions without fitting."""
    m=frozen_manifest()
    pred_path,label_path=Path(pred_path),Path(label_path)
    evidence=json.loads(pred_path.with_suffix('.manifest.json').read_text())
    if sha(pred_path)!=evidence['predictions_sha256'] or evidence['freeze_manifest_sha256']!=sha(ROOT/'artifacts/frozen/freeze_manifest.json'):
        raise ValueError('Prediction/freeze evidence mismatch')
    target=ROOT/'artifacts/m6_reveal'
    if target.exists():
        raise ValueError('Reveal results already exist; no overwrite or retuning permitted')
    labels=pd.read_csv(label_path)
    if labels.observation_id.duplicated().any() or labels[LABEL].isna().any() or not labels[LABEL].isin([0,1]).all():
        raise ValueError('Invalid reveal labels')
    predictions=pd.read_csv(pred_path,dtype={'CIK':'string'})
    if set(labels.observation_id)!=set(predictions.observation_id):
        raise ValueError('Reveal IDs must match the complete preserved prediction set')
    d=predictions.merge(labels[['observation_id',LABEL]],on='observation_id',validate='one_to_one')
    if d[LABEL].nunique()!=2:
        raise ValueError('AUROC comparison requires both revealed classes')
    target.mkdir(parents=True)
    records=[]
    for kind in ['model1','model2']:
        records.append(dict(model=kind,**metrics(d[LABEL],d[f'{kind}_score'],m['models'][kind]['threshold'])))
        d[f'{kind}_case_type']=np.select([
            d[LABEL].eq(1)&d[f'{kind}_yhat'].eq(1),d[LABEL].eq(0)&d[f'{kind}_yhat'].eq(0),
            d[LABEL].eq(0)&d[f'{kind}_yhat'].eq(1)],['TP','TN','FP'],default='FN')
    pd.DataFrame(records).to_csv(target/'metrics.csv',index=False)
    d.to_csv(target/'case_review.csv',index=False)
    # Paired firm bootstrap: resample firm clusters, preserving both models' paired rows.
    rng=np.random.default_rng(42)
    groups=d.CIK.unique()
    indices={g:np.flatnonzero(d.CIK.eq(g)) for g in groups}
    samples=[]
    for _ in range(bootstrap_replicates):
        idx=np.concatenate([indices[g] for g in rng.choice(groups,len(groups),replace=True)])
        b=d.iloc[idx]
        if b[LABEL].nunique()!=2:
            continue
        rec={}
        for kind in ['model1','model2']:
            vals=metrics(b[LABEL],b[f'{kind}_score'],m['models'][kind]['threshold'])
            for key in ['average_precision','auroc','precision','recall','f1']:
                rec[f'{kind}_{key}']=vals[key]
        rec['auroc_difference_model2_minus_model1']=rec['model2_auroc']-rec['model1_auroc']
        samples.append(rec)
    boot=pd.DataFrame(samples)
    ci=boot.quantile([.025,.975]).T.rename(columns={.025:'lower_95',.975:'upper_95'})
    ci.to_csv(target/'firm_bootstrap_intervals.csv')
    write_json(target/'reveal_manifest.json',dict(created_utc=utcnow(),
        prediction_sha256=sha(pred_path),label_sha256=sha(label_path),bootstrap_valid=len(samples),
        model_retrained=False,case_explanations='PENDING actual accounting review; do not infer causes from case types'))
    print('Reveal evaluated using preserved predictions. No fitting or tuning executed.')

def main():
    """Dispatch the requested workflow stage; normal reading does not execute a stage."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['audit','develop','freeze','predict','reveal'])
    p.add_argument('--allow-unapproved',action='store_true',
                   help='Record unconfirmed local decisions without asserting approval; integrity and timing checks still apply.')
    p.add_argument('--input');p.add_argument('--output');p.add_argument('--labels')
    args=p.parse_args()
    if args.stage=='audit':audit()
    elif args.stage=='develop':develop()
    elif args.stage=='freeze':freeze(allow_unapproved=args.allow_unapproved)
    elif args.stage=='predict':
        if not args.input or not args.output:p.error('predict requires --input and --output')
        predict_blind(args.input,args.output)
    else:
        if not args.input or not args.labels:p.error('reveal requires --input prediction file and --labels')
        evaluate_reveal(args.input,args.labels)

if __name__=='__main__':
    # Stable module identity is required for pipelines loaded in another process.
    from risk_workflow import main as module_main
    module_main()
