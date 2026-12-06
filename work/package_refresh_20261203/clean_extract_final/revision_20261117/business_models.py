"""Reusable accounting-feature experiment, isolated from earlier frozen artifacts.

Only train.csv and validation.csv are opened by develop(). No blind data are read.
The feature formulas and threshold policy are declared here before evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LABEL='AAER_related'
FEATURES=['receivables_to_revenue_rebuilt','earnings_cash_gap_to_assets',
          'gross_profit_to_revenue_rebuilt','inventory_to_revenue_rebuilt',
          'net_income_to_ending_assets','asset_growth_supplied']
RAW=['accounts_receivable','revenue','net_income','operating_cash_flow',
     'total_assets','gross_profit','inventory','asset_growth']
SEED=42


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_ratio(numerator,denominator):
    """Positive finite denominators only. Undefined values stay missing, never zero.

    Tiny positive denominators can still create extremes; fold-fitted clipping
    addresses their leverage. This rule is a project proposal, not a faculty rule.
    """
    valid=numerator.notna() & denominator.notna() & np.isfinite(numerator) & np.isfinite(denominator) & denominator.gt(0)
    result=pd.Series(np.nan,index=numerator.index,dtype=float)
    result.loc[valid]=numerator.loc[valid]/denominator.loc[valid]
    return result.replace([np.inf,-np.inf],np.nan)


class BusinessFeatures(BaseEstimator,TransformerMixin):
    """Build named economic constructs without fitting on labels or changing X.

    Supplied ROA/accruals are intentionally not reinterpreted. The newly named
    earnings-cash gap uses ending assets; it is not RSST or a claimed M-score input.
    """
    def fit(self,X,y=None):
        self.transform(X)
        return self

    def transform(self,X):
        if not isinstance(X,pd.DataFrame) or X.columns.duplicated().any():
            raise ValueError('Expected DataFrame with unique column names')
        if not set(RAW).issubset(X.columns):
            raise ValueError('Missing raw inputs: '+str(sorted(set(RAW)-set(X.columns))))
        if not all(pd.api.types.is_numeric_dtype(X[c]) for c in RAW):
            raise ValueError('Financial input strings require source review')
        f=pd.DataFrame(index=X.index)
        f[FEATURES[0]]=safe_ratio(X.accounts_receivable,X.revenue)
        f[FEATURES[1]]=safe_ratio(X.net_income-X.operating_cash_flow,X.total_assets)
        f[FEATURES[2]]=safe_ratio(X.gross_profit,X.revenue)
        f[FEATURES[3]]=safe_ratio(X.inventory,X.revenue)
        f[FEATURES[4]]=safe_ratio(X.net_income,X.total_assets)
        f[FEATURES[5]]=X.asset_growth.replace([np.inf,-np.inf],np.nan)
        return f[FEATURES]


class TrainingClip(BaseEstimator,TransformerMixin):
    """Fit 1st/99th percentile bounds on training rows only; transform reuses those bounds."""
    def fit(self,X,y=None):
        a=np.asarray(X,dtype=float)
        if np.isnan(a).all(axis=0).any():
            raise ValueError('All-missing input in a fitting partition')
        self.low_=np.nanquantile(a,.01,axis=0)
        self.high_=np.nanquantile(a,.99,axis=0)
        return self

    def transform(self,X):
        return np.clip(np.asarray(X,dtype=float),self.low_,self.high_)


def pipeline(model):
    """Build a separate ratio experiment; it does not replace the retained frozen models."""
    estimator=LogisticRegression(solver='liblinear',max_iter=3000,random_state=SEED) if model=='logistic' else RandomForestClassifier(n_estimators=120,n_jobs=1,random_state=SEED)
    return Pipeline([('construct',BusinessFeatures()),('clip',TrainingClip()),
                     ('impute',SimpleImputer(strategy='median',add_indicator=True)),
                     ('scale',StandardScaler()),('model',estimator)])


def parameter_grid(model):
    """Declare eight candidate configurations per model before the grouped search."""
    return {'model__C':[.01,.1,1.,10.],'model__class_weight':[None,'balanced']} if model=='logistic' else {
        'model__max_depth':[3,6],'model__min_samples_leaf':[5,15],
        'model__class_weight':[None,'balanced_subsample']}


def folds(frame,n_splits):
    """Create reproducible company-grouped folds with both classes in each partition."""
    result=list(StratifiedGroupKFold(n_splits,shuffle=True,random_state=SEED).split(frame,frame[LABEL],frame.CIK))
    for fit,hold in result:
        if set(frame.iloc[fit].CIK)&set(frame.iloc[hold].CIK):raise ValueError('Company overlap in CV')
        if min(frame.iloc[fit][LABEL].nunique(),frame.iloc[hold][LABEL].nunique())<2:raise ValueError('CV partition lacks a class')
    return result


def metrics(y,score,threshold):
    """Summarize fixed-cutoff errors and score ranking for one shared evaluation sample."""
    predicted=np.asarray(score)>=threshold
    tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
    return dict(n=len(y),base_rate=float(np.mean(y)),average_precision=float(average_precision_score(y,score)),
        auroc=float(roc_auc_score(y,score)),precision=float(precision_score(y,predicted,zero_division=0)),
        recall=float(recall_score(y,predicted,zero_division=0)),f1=float(f1_score(y,predicted,zero_division=0)),
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),threshold=float(threshold),flagged=int(predicted.sum()),
        alert_share=float(predicted.mean()))


def develop(project,out):
    """Tune using training only; derive thresholds from nested OOF; evaluate validation.

    A 10% training-score alert budget is an explicit engineering scenario. It is
    not claimed to be an agreed business cost optimum or an exact future capacity.
    Freeze its scalar 90th-percentile threshold before any subsequent blind score.
    """
    project,out=Path(project).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('Output exists; keep earlier experiment evidence')
    if any(out==project/n or project/n in out.parents for n in ['read-only','Account_CS_data']):raise ValueError('Protected source folder')
    data=[]
    for filename in ['train.csv','validation.csv']:
        f=pd.read_csv(project/'Account_CS_data'/filename,dtype={'CIK':'string','observation_id':'string'})
        if not set(RAW+[LABEL,'CIK','observation_id','fiscal_year']).issubset(f):raise ValueError('Invalid schema')
        if f[['CIK','observation_id','fiscal_year',LABEL]].isna().any().any() or not f[LABEL].isin([0,1]).all():raise ValueError('Invalid key/label')
        if f.observation_id.duplicated().any() or f.duplicated(['CIK','fiscal_year']).any():raise ValueError('Duplicate key')
        data.append(f)
    train,validation=data
    if set(train.CIK)&set(validation.CIK) or set(train.observation_id)&set(validation.observation_id):raise ValueError('Development split overlap')
    out.mkdir(parents=True)
    features=BusinessFeatures().transform(train)
    features.describe(percentiles=[.01,.5,.99]).T.assign(missing_n=features.isna().sum()).to_csv(out/'engineered_training_profile.csv')
    outer=folds(train,5)
    assignments=train[['observation_id','CIK','fiscal_year']].copy()
    assignments['fold']=0
    for i,(_,hold) in enumerate(outer,1):assignments.loc[hold,'fold']=i
    assignments.to_csv(out/'outer_folds.csv',index=False)
    records,configs,search_records=[],{},[]
    validation_predictions=validation[['observation_id','CIK','fiscal_year',LABEL]].copy()
    with threadpool_limits(limits=1):
        for model in ['logistic','forest']:
            oof=np.full(len(train),np.nan)
            for number,(fit,hold) in enumerate(outer,1):
                fitting=train.iloc[fit]
                inner=GridSearchCV(pipeline(model),parameter_grid(model),scoring='average_precision',cv=folds(fitting,3),n_jobs=1,error_score='raise')
                inner.fit(fitting,fitting[LABEL])
                oof[hold]=inner.predict_proba(train.iloc[hold])[:,1]
                search_records.append(dict(model=model,outer_fold=number,fit_n=len(fit),hold_n=len(hold),best_params=inner.best_params_,inner_cv_ap=inner.best_score_))
                print(model,'nested fold',number,'complete',flush=True)
            if not np.isfinite(oof).all():raise ValueError('Incomplete OOF coverage')
            # Only training nested-OOF scores determine this numeric threshold.
            threshold=float(np.quantile(oof,.90))
            pd.DataFrame({'observation_id':train.observation_id,'label':train[LABEL],'nested_oof_score':oof}).to_csv(out/(model+'_nested_oof.csv'),index=False)
            final=GridSearchCV(pipeline(model),parameter_grid(model),scoring='average_precision',cv=outer,n_jobs=1,error_score='raise')
            final.fit(train,train[LABEL])
            pd.DataFrame(final.cv_results_).to_csv(out/(model+'_final_search.csv'),index=False)
            score=final.predict_proba(validation)[:,1]
            row=dict(model=model,**metrics(validation[LABEL],score,threshold),nested_oof_ap=float(average_precision_score(train[LABEL],oof)))
            records.append(row)
            validation_predictions[model+'_score']=score
            validation_predictions[model+'_prediction']=(score>=threshold).astype(int)
            path=out/(model+'.joblib');joblib.dump(final.best_estimator_,path)
            configs[model]=dict(best_params=final.best_params_,threshold=threshold,threshold_rule='90th percentile of nested training OOF scores; 10% training alert-budget scenario',model_sha256=sha(path))
            print(model,'validation metrics:',row,flush=True)
    pd.DataFrame(records).to_csv(out/'validation_metrics.csv',index=False)
    validation_predictions.to_csv(out/'validation_predictions.csv',index=False)
    for model in ['always_positive','always_negative']:
        records.append(dict(model=model,**metrics(validation[LABEL],np.full(len(validation),train[LABEL].mean()),0. if model=='always_positive' else 1.)))
    pd.DataFrame(records).to_csv(out/'comparison_with_baselines.csv',index=False)
    (out/'nested_search_record.json').write_text(json.dumps(search_records,indent=2)+'\n')
    manifest=dict(state='DEVELOPMENT_CANDIDATE_NOT_FROZEN',features=FEATURES,raw_inputs=RAW,models=configs,
        source_hashes={n:sha(project/'Account_CS_data'/n) for n in ['train.csv','validation.csv']},
        code_sha256=sha(Path(__file__)),seed=SEED,cv='Five outer company-grouped folds, three inner company-grouped folds; AP tuning',
        tuning_budget='8 settings per model per search; 120 trees per forest',
        timing='Retrospective snapshot only; source availability is not verified',
        threshold_scope='Fixed numeric thresholds from training only; future alert share can differ from 10%',
        no_blind_data_read=True,previous_frozen_artifacts_modified=False,
        limitations=['Positive-denominator ratio policy is a documented proposal.',
            'Conditional matched-control sampling makes validation precision population-dependent.',
            'No claim that raw levels are useless or that these formulas reproduce published M/F scores.',
            'No post-reveal or blind-label-driven optimization; no new blind scoring in this experiment.'])
    (out/'development_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True);p.add_argument('--out',required=True)
    args=p.parse_args()
    # Use a stable module identity so saved transformers load in another process.
    from business_models import develop as module_develop
    module_develop(args.project,args.out)
