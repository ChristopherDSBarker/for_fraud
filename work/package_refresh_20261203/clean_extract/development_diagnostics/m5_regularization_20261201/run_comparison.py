"""Train-only M5 sensitivity: shared company-disjoint outer folds, nested tuning.
Run from any directory with Python and requirements-continuation.txt installed.
Writes only this isolated experiment folder; never reads validation or blind data.
"""
import os
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
import sys, json, hashlib, platform
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from joblib import parallel_backend
import risk_workflow as rw
OUT = Path(__file__).resolve().parent
SEEDS = [42, 43, 44, 45, 46]
GRIDS = {
 'nested_logistic': {'model__C': [.003, .01, .03, .1, .3], 'model__penalty': ['l1', 'l2']},
 'nested_regularized_forest': [
  {'model__n_estimators': [500], 'model__max_depth': [d],
   'model__min_samples_leaf': [l], 'model__max_features': [f]}
  for d,l,f in [(3,40,.3), (4,30,.4), (5,20,.5)]]}

def save(name, obj):
 (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def run():
 data_path = ROOT/'Account_CS_data/train.csv'
 df = pd.read_csv(data_path, dtype={'CIK': str, 'observation_id': str})
 assert df.observation_id.is_unique and not df[['CIK', rw.LABEL]].isna().any().any()
 assert set(df[rw.LABEL].unique()) == {0,1}
 X,y = df[rw.FEATURES], df[rw.LABEL]
 # Save the complete protocol before fitting; no outcome-dependent edits to the grid.
 save('protocol.json', {'purpose':'Retrospective M5 development sensitivity; no adoption or refreeze',
  'data':'Account_CS_data/train.csv', 'sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),
  'features':rw.FEATURES, 'n':len(df), 'positives':int(y.sum()),
  'outer_seeds':SEEDS, 'outer_folds':5, 'inner_folds':3,
  'group':'CIK', 'scoring':'average_precision', 'grids':GRIDS,
  'threshold':.5, 'zero_alert_precision':'undefined (not replaced by zero)',
  'preprocessing':'Existing named selection, train-fitted 1/99% clipping, median+indicators, scaling',
  'selection':'Inner-CV AP only; no selection using outer metrics; no acceptance/significance cutoff',
  'limitations':['Train data previously used for development; retrospective not independent confirmation',
   'Repeated fold estimates are dependent; SD is descriptive, not a confidence interval',
   'Fixed baseline hyperparameters were previously selected on this training dataset',
   'No new validation evaluation, blind scoring, feature expansion, or frozen-model replacement'],
  'versions':{'python':platform.python_version(), 'sklearn':sklearn.__version__, 'numpy':np.__version__, 'pandas':pd.__version__},
  'methods_sources':['https://scikit-learn.org/1.6/auto_examples/model_selection/plot_nested_cross_validation_iris.html',
   'https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html']})
 metrics, predictions = [], []
 for repeat,seed in enumerate(SEEDS,1):
  outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
  for fold,(a,b) in enumerate(outer.split(X,y,df.CIK),1):
   assert not set(df.CIK.iloc[a]) & set(df.CIK.iloc[b])
   inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed+100).split(X.iloc[a], y.iloc[a], df.CIK.iloc[a]))
   for u,v in inner:
    assert not set(df.CIK.iloc[a].iloc[u]) & set(df.CIK.iloc[a].iloc[v])
   for arm in ['fixed_logistic','nested_logistic','fixed_forest','nested_regularized_forest']:
    logistic = 'logistic' in arm
    pipe = rw.build_pipeline('model1' if logistic else 'model2')
    pipe.set_params(**({'model__C':.01} if logistic else {'model__max_depth':6,'model__min_samples_leaf':10,'model__max_features':'sqrt'}))
    if arm in GRIDS:
     search = GridSearchCV(pipe, GRIDS[arm], cv=inner, scoring='average_precision', n_jobs=4, error_score='raise')
     with parallel_backend('loky', inner_max_num_threads=1):
      search.fit(X.iloc[a],y.iloc[a])
     fitted,params = search.best_estimator_,search.best_params_
    else:
     fitted=pipe.fit(X.iloc[a],y.iloc[a]); params={k:v for k,v in pipe.get_params().items() if k.startswith('model__')}
    p=fitted.predict_proba(X.iloc[b])[:,1]
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    tn,fp,fn,tp = confusion_matrix(y.iloc[b],p>=.5,labels=[0,1]).ravel()
    metrics.append({'repeat':repeat,'seed':seed,'fold':fold,'arm':arm,'n':len(b),
     'positives':int(y.iloc[b].sum()),'ap':average_precision_score(y.iloc[b],p),
     'auroc':roc_auc_score(y.iloc[b],p),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
     'parameters':json.dumps(params,sort_keys=True)})
    predictions.extend({'repeat':repeat,'fold':fold,'arm':arm,'observation_id':df.observation_id.iloc[i],
      'AAER_related':int(y.iloc[i]),'score':float(score)} for i,score in zip(b,p))
   pd.DataFrame(metrics).to_csv(OUT/'fold_metrics.csv',index=False)
   print(f'Repeat {repeat}/5 fold {fold}/5 complete',flush=True)
 pd.DataFrame(predictions).to_csv(OUT/'outer_predictions.csv',index=False)
 m=pd.DataFrame(metrics); rows=[]
 for arm,g in m.groupby('arm'):
  base='fixed_logistic' if 'logistic' in arm else 'fixed_forest'
  paired=g.merge(m[m.arm==base][['repeat','fold','ap']],on=['repeat','fold'],suffixes=('','_baseline'))
  delta=paired.ap-paired.ap_baseline
  rows.append({'arm':arm,'mean_fold_ap':g.ap.mean(),'sd_fold_ap':g.ap.std(),
   'mean_paired_ap_gain':delta.mean(),'sd_paired_ap_gain':delta.std(),
   'folds_better_than_family_baseline':int((delta>0).sum()),'folds':len(g),
   'pooled_repeated_oof_ap':average_precision_score(pd.DataFrame(predictions).query('arm == @arm').AAER_related,
     pd.DataFrame(predictions).query('arm == @arm').score)})
 pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False),flush=True)

def run_features():
 # A second, explicitly sequential experiment. Previous outer results motivate
 # this exploration, so its estimates are not independent confirmation either.
 df = pd.read_csv(ROOT/'Account_CS_data/train.csv', dtype={'CIK': str, 'observation_id': str})
 additions = ['revenue','receivables_to_revenue','inventory_to_sales','leverage']
 choices = [rw.FEATURES] + [rw.FEATURES+[c] for c in additions]
 save('feature_protocol.json', {'stage':'Exploratory follow-up after regularization results',
  'choices':choices,'outer_seeds':SEEDS,'outer_folds':5,'inner_folds':3,
  'selection':'Inner AP; frozen forest hyperparameters otherwise unchanged',
  'rationale':{'revenue':'Activity and scale; may proxy company size',
   'receivables_to_revenue':'Receivable intensity; credit terms and collection are alternatives',
   'inventory_to_sales':'Inventory intensity; product mix and seasonality are alternatives',
   'leverage':'Financing pressure; capital structure is a legitimate alternative'},
  'status':'Candidates only, not team-approved final inputs',
  'timing':'Existing supplied snapshot fields; historical availability not authenticated'})
 metrics,preds=[],[]
 for repeat,seed in enumerate(SEEDS,1):
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(df,df[rw.LABEL],df.CIK),1):
   assert not set(df.CIK.iloc[a]) & set(df.CIK.iloc[b])
   inner=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed+100).split(df.iloc[a],df[rw.LABEL].iloc[a],df.CIK.iloc[a]))
   for u,v in inner:
    assert not set(df.CIK.iloc[a].iloc[u]) & set(df.CIK.iloc[a].iloc[v])
   pipe=rw.build_pipeline('model2').set_params(model__max_depth=6,model__min_samples_leaf=10,model__max_features='sqrt')
   search=GridSearchCV(pipe,{'select__features':choices},cv=inner,scoring='average_precision',n_jobs=4,error_score='raise')
   with parallel_backend('loky',inner_max_num_threads=1):search.fit(df.iloc[a],df[rw.LABEL].iloc[a])
   p=search.predict_proba(df.iloc[b])[:,1]
   tn,fp,fn,tp=confusion_matrix(df[rw.LABEL].iloc[b],p>=.5,labels=[0,1]).ravel()
   metrics.append({'repeat':repeat,'fold':fold,'arm':'nested_one_feature_forest','n':len(b),
    'positives':int(df[rw.LABEL].iloc[b].sum()),'ap':average_precision_score(df[rw.LABEL].iloc[b],p),
    'auroc':roc_auc_score(df[rw.LABEL].iloc[b],p),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
    'parameters':json.dumps(search.best_params_)})
   preds.extend({'repeat':repeat,'fold':fold,'arm':'nested_one_feature_forest','observation_id':df.observation_id.iloc[i],
     'AAER_related':int(df[rw.LABEL].iloc[i]),'score':float(score)} for i,score in zip(b,p))
   pd.DataFrame(metrics).to_csv(OUT/'feature_fold_metrics.csv',index=False)
   print(f'Feature repeat {repeat}/5 fold {fold}/5 complete',flush=True)
 pd.DataFrame(preds).to_csv(OUT/'feature_outer_predictions.csv',index=False)
 base=pd.read_csv(OUT/'fold_metrics.csv').query("arm == 'fixed_forest'")
 m=pd.DataFrame(metrics); paired=m.merge(base[['repeat','fold','ap']],on=['repeat','fold'],suffixes=('','_base'))
 print('Feature mean AP:',m.ap.mean(),'paired gain:',(paired.ap-paired.ap_base).mean(),flush=True)

# Follow-up adds only named accounting fields and deterministic row-wise features.
# No transform below learns population statistics outside a pipeline fit.
FOLLOWUP_FIELDS = rw.FEATURES + ['revenue','total_assets','receivables_to_revenue','inventory_to_sales','leverage']

def engineered(frame):
 a=frame.loc[:,FOLLOWUP_FIELDS].replace([np.inf,-np.inf],np.nan).astype(float).copy()
 denom=a.total_assets.where(a.total_assets>0)
 a['revenue_to_assets_new']=a.revenue/denom
 a['log_assets_new']=np.log(denom)
 a['missing_count_four_new']=a[rw.FEATURES].isna().sum(axis=1).astype(float)
 return a.replace([np.inf,-np.inf],np.nan)

FOLLOWUP_ARMS = {
 'rf_revenue': rw.FEATURES+['revenue'],
 'rf_revenue_to_assets': rw.FEATURES+['revenue_to_assets_new'],
 'rf_log_assets': rw.FEATURES+['log_assets_new'],
 'rf_ratio_and_log_assets': rw.FEATURES+['revenue_to_assets_new','log_assets_new'],
 'rf_missing_count': rw.FEATURES+['missing_count_four_new'],
 'rf_receivables_ratio': rw.FEATURES+['receivables_to_revenue'],
 'rf_inventory_ratio': rw.FEATURES+['inventory_to_sales'],
 'rf_leverage': rw.FEATURES+['leverage'],
 'boost_four': rw.FEATURES,
 'boost_revenue': rw.FEATURES+['revenue']}
BOOST_GRID = [{'model__max_depth':[d],'model__max_leaf_nodes':[l],
 'model__min_samples_leaf':[m],'model__l2_regularization':[r],
 'model__max_iter':[100],'model__learning_rate':[.05]}
 for d,l,m,r in [(2,4,30,1.),(3,7,30,1.),(3,7,40,10.)]]

def dry_checks():
 # Boundary, adversarial-column and row-independence checks require no fitting.
 f=pd.DataFrame({c:[1.,2.,3.,4.] for c in FOLLOWUP_FIELDS})
 f['total_assets']=[0.,-1.,np.nan,2.]
 f['revenue']=[1.,1.,1.,-4.]
 a=engineered(f)
 assert a.revenue_to_assets_new.iloc[:3].isna().all()
 assert a.log_assets_new.iloc[:3].isna().all()
 assert a.revenue_to_assets_new.iloc[3]==-2.
 pd.testing.assert_frame_equal(a,engineered(f.assign(AAER_related=[1,0,1,0],CIK=['SECRET']*4,future_outcome=100)))
 pd.testing.assert_frame_equal(a.iloc[[3]].reset_index(drop=True),engineered(f.iloc[[3]]).reset_index(drop=True))
 f.loc[3,rw.FEATURES[0]]=np.inf
 assert engineered(f).missing_count_four_new.iloc[3]==1.
 assert not set(['AAER_related','CIK','fiscal_year','observation_id']) & set(a.columns)
 print('Dry checks pass: denominator boundaries, infinities, missing count, row independence and adversarial metadata.',flush=True)

def run_followup():
 from datetime import datetime, timezone
 from sklearn.ensemble import HistGradientBoostingClassifier
 from threadpoolctl import threadpool_limits
 dry_checks()
 path=ROOT/'Account_CS_data/train.csv'
 df=pd.read_csv(path,dtype={'CIK':str,'observation_id':str})
 prior=json.loads((OUT/'protocol.json').read_text())
 assert hashlib.sha256(path.read_bytes()).hexdigest()==prior['sha256']
 assert df.observation_id.is_unique and set(df[rw.LABEL].unique())=={0,1}
 X=engineered(df);y=df[rw.LABEL]
 save('followup_protocol.json',{'recorded_before_fit_utc':datetime.now(timezone.utc).isoformat(),
  'stage':'Sequential exploratory M5 follow-up; prior comparisons already observed',
  'train_sha256':prior['sha256'],'outer_seeds':SEEDS,'outer_folds':5,'inner_folds':3,
  'arms':FOLLOWUP_ARMS,'boost_grid':BOOST_GRID,'threshold':.5,'scoring':'average_precision',
  'formula_rules':{'revenue_to_assets_new':'revenue / total_assets when total_assets > 0 and both finite; otherwise missing',
    'log_assets_new':'natural log(total_assets) when finite and positive; otherwise missing',
    'missing_count_four_new':'count missing/nonfinite values among the four frozen fields'},
  'common_eligible_rows':len(df),'forest':'Original 200-tree depth-6 leaf-10 sqrt-feature settings, not tuned again',
  'boosting':'Same clipping, median+indicators and scaling pipeline; early_stopping=False to avoid ungrouped internal validation; three inner-CV configurations',
  'decision_policy':'precision@25 ranks each outer held-out fold; ties resolved by observation_id ascending; no cutoff tuning',
  'uncertainty':'Fold SD descriptive. Company bootstrap of already saved OOF scores is conditional and does not include refit/selection uncertainty',
  'forbidden_inputs':['validation.csv','blind_test_features.csv','future_blind_test_features.csv','blind outcomes','leaderboard scores'],
  'sources':['https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html',
   'https://www.jmlr.org/papers/v5/grandvalet04a.html','https://github.com/JarFraud/FraudDetection']})
 # Profile numeric coverage without selecting candidates using outcomes.
 X.agg(['count','min','median','max']).T.assign(missing_n=X.isna().sum(),missing_pct=100*X.isna().mean()).to_csv(OUT/'followup_profile.csv',index_label='feature')
 metrics,preds=[],[]
 for repeat,seed in enumerate(SEEDS,1):
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,df.CIK),1):
   assert not set(df.CIK.iloc[a]) & set(df.CIK.iloc[b])
   inner=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed+100).split(X.iloc[a],y.iloc[a],df.CIK.iloc[a]))
   for u,v in inner:assert not set(df.CIK.iloc[a].iloc[u]) & set(df.CIK.iloc[a].iloc[v])
   for arm,fields in FOLLOWUP_ARMS.items():
    pipe=rw.build_pipeline('model2').set_params(select__features=fields,model__max_depth=6,model__min_samples_leaf=10,model__max_features='sqrt')
    if arm.startswith('boost'):
     pipe.set_params(model=HistGradientBoostingClassifier(early_stopping=False,random_state=42))
     search=GridSearchCV(pipe,BOOST_GRID,cv=inner,scoring='average_precision',n_jobs=4,error_score='raise')
     with parallel_backend('loky',inner_max_num_threads=1),threadpool_limits(limits=1):search.fit(X.iloc[a],y.iloc[a])
     fitted=search.best_estimator_;params=search.best_params_
    else:
     with threadpool_limits(limits=1):fitted=pipe.fit(X.iloc[a],y.iloc[a])
     params={'features':fields,'forest':'Original hyperparameters'}
    with threadpool_limits(limits=1):p=fitted.predict_proba(X.iloc[b])[:,1]
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    tn,fp,fn,tp=confusion_matrix(y.iloc[b],p>=.5,labels=[0,1]).ravel()
    ranked=pd.DataFrame({'id':df.observation_id.iloc[b].to_numpy(),'y':y.iloc[b].to_numpy(),'score':p}).sort_values(['score','id'],ascending=[False,True],kind='mergesort')
    metrics.append({'repeat':repeat,'fold':fold,'arm':arm,'n':len(b),'positives':int(y.iloc[b].sum()),
     'ap':average_precision_score(y.iloc[b],p),'auroc':roc_auc_score(y.iloc[b],p),
     'precision_at_25':ranked.head(25).y.mean(),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'parameters':json.dumps(params,sort_keys=True)})
    preds.extend({'repeat':repeat,'fold':fold,'arm':arm,'observation_id':df.observation_id.iloc[i],
     'AAER_related':int(y.iloc[i]),'score':float(score)} for i,score in zip(b,p))
   pd.DataFrame(metrics).to_csv(OUT/'followup_fold_metrics.csv',index=False)
   print(f'Follow-up repeat {repeat}/5 fold {fold}/5 complete',flush=True)
 pd.DataFrame(preds).to_csv(OUT/'followup_outer_predictions.csv',index=False)
 print(pd.DataFrame(metrics).groupby('arm')[['ap','precision_at_25']].mean().to_string(),flush=True)

def summarize_followup():
 # Resample companies jointly across candidates using already-fitted OOF scores.
 # This is conditional sampling sensitivity, not uncertainty from model refitting.
 df=pd.read_csv(ROOT/'Account_CS_data/train.csv',dtype={'CIK':str,'observation_id':str}).sort_values('observation_id')
 base=pd.read_csv(OUT/'outer_predictions.csv',dtype={'observation_id':str}).query("arm=='fixed_forest'")
 new=pd.read_csv(OUT/'followup_outer_predictions.csv',dtype={'observation_id':str})
 allp=pd.concat([base,new],ignore_index=True)
 foldm=pd.concat([pd.read_csv(OUT/'fold_metrics.csv').query("arm=='fixed_forest'"),pd.read_csv(OUT/'followup_fold_metrics.csv')],ignore_index=True)
 assert not allp.duplicated(['arm','repeat','observation_id']).any()
 assert allp.score.between(0,1).all()
 # Rebuild original folds from seeds and audit every score against its source label.
 for repeat,seed in enumerate(SEEDS,1):
  source=df.reset_index(drop=True)
  # Saved split positions refer to the original CSV order, not sorted ID order.
  source=pd.read_csv(ROOT/'Account_CS_data/train.csv',dtype={'CIK':str,'observation_id':str})
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(source,source[rw.LABEL],source.CIK),1):
   assert not set(source.CIK.iloc[a]) & set(source.CIK.iloc[b])
   for arm in allp.arm.unique():
    pred=allp.query('arm==@arm and repeat==@repeat and fold==@fold')
    assert set(pred.observation_id)==set(source.observation_id.iloc[b])
    joined=pred.merge(source[['observation_id',rw.LABEL]],on='observation_id',validate='one_to_one',suffixes=('','_source'))
    assert (joined.AAER_related==joined.AAER_related_source).all()
    metric=foldm.query('arm==@arm and repeat==@repeat and fold==@fold').iloc[0]
    np.testing.assert_allclose([average_precision_score(pred.AAER_related,pred.score),roc_auc_score(pred.AAER_related,pred.score)], [metric.ap,metric.auroc],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(confusion_matrix(pred.AAER_related,pred.score>=.5,labels=[0,1]).ravel(),metric[['tn','fp','fn','tp']].astype(int))
    q=pred.sort_values(['score','observation_id'],ascending=[False,True],kind='mergesort').head(25).AAER_related.mean()
    foldm.loc[(foldm.arm==arm)&(foldm.repeat==repeat)&(foldm.fold==fold),'precision_at_25']=q
 ids=df.observation_id.tolist(); y=df.AAER_related.to_numpy()
 arms=sorted(allp.arm.unique())
 scores={arm:np.array([allp.loc[(allp.arm==arm)&(allp.repeat==rep)].set_index('observation_id').loc[ids].score.to_numpy() for rep in range(1,6)]) for arm in arms}
 pooled={arm:np.mean([average_precision_score(y,p) for p in scores[arm]]) for arm in arms}
 groups=[np.flatnonzero(df.CIK.to_numpy()==c) for c in sorted(df.CIK.unique())]
 rng=np.random.default_rng(211); boot={arm:[] for arm in arms}
 for iteration in range(500):
  idx=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
  assert len(np.unique(y[idx]))==2
  base_ap=np.mean([average_precision_score(y[idx],p[idx]) for p in scores['fixed_forest']])
  for arm in arms:
   value=np.mean([average_precision_score(y[idx],p[idx]) for p in scores[arm]])-base_ap
   boot[arm].append(value)
 rows=[]
 for arm in arms:
  g=foldm.query('arm==@arm');b=foldm.query("arm=='fixed_forest'")
  paired=g.merge(b[['repeat','fold','ap','precision_at_25']],on=['repeat','fold'],suffixes=('','_base'))
  delta=paired.ap-paired.ap_base
  lo,hi=np.quantile(boot[arm],[.025,.975])
  rows.append({'arm':arm,'mean_fold_ap':g.ap.mean(),'sd_fold_ap':g.ap.std(),
   'mean_fold_ap_gain':delta.mean(),'fold_ap_gain_sd':delta.std(),'better_fold_count':int((delta>0).sum()),'fold_count':25,
   'mean_precision_at_25':g.precision_at_25.mean(),'mean_p25_gain':(paired.precision_at_25-paired.precision_at_25_base).mean(),
   'mean_repeat_pooled_oof_ap':pooled[arm],'pooled_ap_gain':pooled[arm]-pooled['fixed_forest'],
   'conditional_company_bootstrap_gain_low':lo,'conditional_company_bootstrap_gain_high':hi,'bootstrap_replicates':500,
   'mean_auroc':g.auroc.mean(),'tn_repeated':int(g.tn.sum()),'fp_repeated':int(g.fp.sum()),'fn_repeated':int(g.fn.sum()),'tp_repeated':int(g.tp.sum())})
 pd.DataFrame(rows).to_csv(OUT/'followup_summary.csv',index=False)
 print(pd.DataFrame(rows)[['arm','mean_fold_ap','mean_fold_ap_gain','better_fold_count','mean_precision_at_25','mean_p25_gain','conditional_company_bootstrap_gain_low','conditional_company_bootstrap_gain_high']].to_string(index=False),flush=True)
 print('Verified 275 outer model-fold records; company bootstrap is conditional on saved fits, not a significance certificate.',flush=True)

def run_seed_average():
 assert hashlib.sha256((ROOT/'Account_CS_data/train.csv').read_bytes()).hexdigest()==json.loads((OUT/'protocol.json').read_text())['sha256']
 from datetime import datetime, timezone
 from threadpoolctl import threadpool_limits
 df=pd.read_csv(ROOT/'Account_CS_data/train.csv',dtype={'CIK':str,'observation_id':str})
 X=engineered(df);y=df[rw.LABEL];fields=rw.FEATURES+['revenue_to_assets_new']
 seeds=list(range(42,52))
 save('seed_average_protocol.json',{'recorded_before_fit_utc':datetime.now(timezone.utc).isoformat(),
  'stage':'Sequential exploration after normalized-revenue comparison',
  'features':fields,'outer_seeds':SEEDS,'component_seeds':seeds,
  'forest':'200 trees per component; depth 6, leaf 10, sqrt; original preprocessing',
  'aggregation':'Arithmetic mean of ten probabilities; no fitted weights or outcome-based seed selection',
  'compute_caveat':'2,000 total trees per outer fit; does not isolate seed diversity from larger tree count',
  'sources':'Only train.csv; no validation/blind scoring, no export or refreeze'})
 prior=pd.read_csv(OUT/'followup_outer_predictions.csv',dtype={'observation_id':str}).query("arm=='rf_revenue_to_assets'")
 rows=[];metrics=[]
 for repeat,split_seed in enumerate(SEEDS,1):
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=split_seed).split(X,y,df.CIK),1):
   assert not set(df.CIK.iloc[a]) & set(df.CIK.iloc[b])
   components=[]
   for seed in seeds:
    pipe=rw.build_pipeline('model2').set_params(select__features=fields,model__max_depth=6,model__min_samples_leaf=10,model__max_features='sqrt',model__random_state=seed)
    with threadpool_limits(limits=1):
     pipe.fit(X.iloc[a],y.iloc[a]);components.append(pipe.predict_proba(X.iloc[b])[:,1])
   values=np.array(components);avg=values.mean(axis=0)
   # Seed 42 must reproduce the already saved single-seed candidate exactly.
   reference=prior.query('repeat==@repeat and fold==@fold').set_index('observation_id').loc[df.observation_id.iloc[b]].score.to_numpy()
   np.testing.assert_allclose(values[0],reference,rtol=0,atol=1e-12)
   tn,fp,fn,tp=confusion_matrix(y.iloc[b],avg>=.5,labels=[0,1]).ravel()
   metrics.append({'repeat':repeat,'fold':fold,'arm':'rf_ratio_seed_average','n':len(b),
     'ap':average_precision_score(y.iloc[b],avg),'auroc':roc_auc_score(y.iloc[b],avg),
     'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)})
   for j,i in enumerate(b):
    row={'repeat':repeat,'fold':fold,'arm':'rf_ratio_seed_average','observation_id':df.observation_id.iloc[i],'AAER_related':int(y.iloc[i]),'score':float(avg[j])}
    row.update({'component_seed_'+str(seed):float(values[k,j]) for k,seed in enumerate(seeds)});rows.append(row)
   pd.DataFrame(metrics).to_csv(OUT/'seed_average_fold_metrics.csv',index=False)
   print(f'Seed average repeat {repeat}/5 fold {fold}/5 complete',flush=True)
 pd.DataFrame(rows).to_csv(OUT/'seed_average_outer_predictions.csv',index=False)
 print('Seed-42 parity passed in all 25 outer folds; ten-seed mean scores saved.',flush=True)


def pooled_ranking_report():
 assert hashlib.sha256((ROOT/'Account_CS_data/train.csv').read_bytes()).hexdigest()==json.loads((OUT/'protocol.json').read_text())['sha256']
 # One 1,309-row ranking per repeat; never concatenate repetitions as new people.
 df=pd.read_csv(ROOT/'Account_CS_data/train.csv',dtype={'CIK':str,'observation_id':str}).sort_values('observation_id')
 ids=df.observation_id.tolist();y=df.AAER_related.to_numpy()
 frames=[pd.read_csv(OUT/'outer_predictions.csv',dtype={'observation_id':str}).query("arm=='fixed_forest'"),
  pd.read_csv(OUT/'followup_outer_predictions.csv',dtype={'observation_id':str}).query("arm in ['rf_revenue','rf_revenue_to_assets','boost_revenue']")]
 if (OUT/'seed_average_outer_predictions.csv').exists():frames.append(pd.read_csv(OUT/'seed_average_outer_predictions.csv',dtype={'observation_id':str}))
 pred=pd.concat(frames,ignore_index=True)
 assert not pred.duplicated(['repeat','arm','observation_id']).any()
 arrays={};records=[]
 def metrics_for(idx,score):
  # Each sampled company carries its years. Stable sorting resolves ties by ID;
  # duplicate bootstrap appearances carry multiplicity, not new unique firms.
  order=np.lexsort((np.asarray(ids)[idx],-score[idx]));labels=y[idx][order]
  return np.array([average_precision_score(y[idx],score[idx])]+[labels[:k].mean() for k in [5,10,25,50]])
 full=np.arange(len(df))
 for arm,g in pred.groupby('arm'):
  vectors=[]
  for repeat,h in g.groupby('repeat'):
   h=h.set_index('observation_id').loc[ids]
   assert len(h)==len(df) and np.array_equal(h.AAER_related,y)
   score=h.score.to_numpy();assert np.isfinite(score).all()
   vectors.append(score);m=metrics_for(full,score)
   row={'arm':arm,'repeat':int(repeat),'n':len(df),'positives':int(y.sum()),'ap':m[0]}
   for j,k in enumerate([5,10,25,50],1):row['p_at_'+str(k)]=m[j];row['lift_at_'+str(k)]=m[j]/y.mean()
   records.append(row)
  arrays[arm]=np.array(vectors)
 pd.DataFrame(records).to_csv(OUT/'pooled_ranking_metrics.csv',index=False)
 groups=[np.flatnonzero(df.CIK.to_numpy()==c) for c in sorted(df.CIK.unique())]
 rng=np.random.default_rng(1211);boot={arm:[] for arm in arrays};boot_prev={arm:[] for arm in arrays}
 for iteration in range(500):
  idx=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
  vals={arm:np.mean([metrics_for(idx,score) for score in mat],axis=0) for arm,mat in arrays.items()}
  for arm in arrays:
   boot[arm].append(vals[arm]-vals['fixed_forest'])
   boot_prev[arm].append(vals[arm]-vals['rf_revenue_to_assets' if arm=='rf_ratio_seed_average' else 'rf_revenue'])
 summary=[]
 for arm,g in pd.DataFrame(records).groupby('arm'):
  record={'arm':arm,'mean_repeat_pooled_ap':g.ap.mean(),'repeat_ap_sd':g.ap.std(),'mean_pooled_p25':g.p_at_25.mean()}
  base=pd.DataFrame(records).query("arm=='fixed_forest'")
  compared=g.merge(base[['repeat','ap','p_at_25']],on='repeat',suffixes=('','_base'))
  record.update(ap_gain_vs_four=(compared.ap-compared.ap_base).mean(),p25_gain_vs_four=(compared.p_at_25-compared.p_at_25_base).mean())
  for j,label in [(0,'ap'),(3,'p25')]:
   lo,hi=np.quantile(np.array(boot[arm])[:,j],[.025,.975]);record[label+'_conditional_gain_low']=lo;record[label+'_conditional_gain_high']=hi
   lo,hi=np.quantile(np.array(boot_prev[arm])[:,j],[.025,.975]);record[label+'_conditional_incremental_low']=lo;record[label+'_conditional_incremental_high']=hi
  record['incremental_comparator']='rf_revenue_to_assets' if arm=='rf_ratio_seed_average' else 'rf_revenue'
  record['bootstrap_replicates']=500;summary.append(record)
 pd.DataFrame(summary).to_csv(OUT/'pooled_ranking_summary.csv',index=False)
 save('pooled_ranking_protocol.json',{'unit':'One unique 1,309-row OOF ranking per repeat; means over five repetitions',
  'bootstrap':'500 paired company resamples; seed 1211; all years follow company; conditional on saved predictions',
  'limitations':['Not a CI for refitting/selection uncertainty','Bootstrap queue includes multiplicities; not a prospective unique-company queue','Top-k is unstable at small k','Cross-fold model score scales may differ; pooled and mean-fold AP are both reported'],
  'k':[5,10,25,50],'ties':'score descending, observation_id ascending','metric':'sklearn average_precision_score; no cutoff',
  'fold_geometry':'Five folds per repeat, five repeats, 240–282 held-out rows per outer fold'})
 print(pd.DataFrame(summary).to_string(index=False),flush=True)

if __name__=='__main__':
 if '--dry-run' in sys.argv: dry_checks()
 elif '--seed-average' in sys.argv: run_seed_average(); pooled_ranking_report()
 elif '--pooled' in sys.argv: pooled_ranking_report()
 elif '--followup' in sys.argv: run_followup(); summarize_followup()
 elif '--summarize' in sys.argv: summarize_followup()
 elif '--features' in sys.argv: run_features()
 else: run()
