"""Bounded competition-only nested grouped experiment; no hidden/public-data reads.

Only train.csv and validation.csv are opened. Validation has a long history of
inspection: this is prospective grouped re-evaluation, not a newly untouched
external test. The nested selector's outer scores evaluate this fixed procedure;
individual-arm outer results are descriptive, not another tuning feedback loop.
No model, cutoff or pre-reveal project artifact is overwritten.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,csv,hashlib,json,time,zipfile,platform,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier,ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits
import predict
HERE=Path(__file__).resolve().parent
BASE=['accounts_receivable','asset_growth','roa','accruals']
SEVEN=BASE+['revenue','leverage','gross_margin_change']
EXPANDED=SEVEN+['inventory_to_sales','receivables_to_revenue','cfo_to_net_income','gross_margin']
HASHES={'train.csv':'75a6c92670ec336dc8509e81e670daebeebbe6d7d06c2ce9920a3843fd611441','validation.csv':'22be9aa3f61bb12642bb77d043e6d305141cc14588afdc62429d76c2d3b470b1'}
P5=dict(learning_rate=.03,max_iter=400,max_leaf_nodes=3,max_depth=2,min_samples_leaf=25,l2_regularization=.3,class_weight=None,early_stopping=False,random_state=42)
DEADLINE=None

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def checkpoint():
 if DEADLINE and time.monotonic()>DEADLINE:raise TimeoutError('Finite experiment time budget reached; partial checkpoints preserved')
def specs():
 return [
 dict(name='P5_10',kind='hgb',fields=SEVEN,mode='quantile',params=P5),
 dict(name='B29',kind='hgb_legacy',fields=BASE+['turnover_new','margin_new','missing_count_new'],params=dict(learning_rate=.03,max_iter=250,max_leaf_nodes=7,max_depth=2,min_samples_leaf=30,l2_regularization=1.,early_stopping=False,random_state=42)),
 dict(name='forest_four',kind='rf',fields=BASE,params=dict(n_estimators=200,max_depth=6,min_samples_leaf=10,max_features='sqrt',random_state=42,n_jobs=2)),
 dict(name='logistic_four',kind='logistic',fields=BASE,params=dict(C=.01,solver='liblinear',max_iter=3000,random_state=42)),
 dict(name='extra_expanded',kind='extra',fields=EXPANDED,params=dict(n_estimators=300,max_depth=7,min_samples_leaf=15,max_features=.7,random_state=42,n_jobs=2)),
 dict(name='forest_expanded',kind='rf',fields=EXPANDED,params=dict(n_estimators=300,max_depth=7,min_samples_leaf=15,max_features=.7,random_state=42,n_jobs=2)),
 dict(name='logistic_expanded',kind='logistic',fields=EXPANDED,params=dict(C=.01,solver='liblinear',max_iter=3000,random_state=42)),
 dict(name='hgb_expanded_quantile',kind='hgb',fields=EXPANDED,mode='quantile',params=dict(P5,max_iter=300,max_leaf_nodes=7,max_depth=3,min_samples_leaf=30,l2_regularization=3.)),
 dict(name='hgb_expanded_raw',kind='hgb',fields=EXPANDED,mode='raw',params=dict(P5,max_iter=300,max_leaf_nodes=7,max_depth=3,min_samples_leaf=30,l2_regularization=3.)),
 dict(name='hgb_industry_year',kind='hgb',fields=EXPANDED,mode='peer_year',params=dict(P5,max_iter=300,max_leaf_nodes=7,max_depth=3,min_samples_leaf=30,l2_regularization=3.)),
 dict(name='svm_expanded',kind='svm',fields=EXPANDED,params=dict(C=1.,gamma='scale',kernel='rbf',probability=False,random_state=42)),
 dict(name='hgb_company_bag',kind='bag',fields=SEVEN,mode='quantile',params=P5,bootstrap_seeds=[101,211,307,401,503])]

def recipes():
 result=[dict(name=s['name'],members=[s['name']],aggregation='probability_average') for s in specs()]
 for name,members,mode in [
  ('rank_three',['P5_10','forest_four','logistic_four'],'fixed_reference_rank'),
  ('prob_three',['P5_10','forest_four','logistic_four'],'probability_average'),
  ('rank_diverse',['P5_10','extra_expanded','logistic_expanded','svm_expanded'],'fixed_reference_rank'),
  ('prob_diverse',['P5_10','hgb_expanded_quantile','extra_expanded','logistic_expanded'],'probability_average'),
  ('rank_trees',['P5_10','B29','extra_expanded'],'fixed_reference_rank'),
  ('prob_bag',['P5_10','hgb_company_bag'],'probability_average')]:result.append(dict(name=name,members=members,aggregation=mode))
 return result

def fit_transform(records,s):
 x=predict.native.matrix(records,s['fields']);p=dict(fields=s['fields'],mode=s['mode'],indicators=True,peer={})
 p['global']=[np.sort(v[np.isfinite(v)]).tolist() for v in x.T]
 if s['mode']=='peer_year':
  industries=np.array([str(r.get('industry','')) for r in records]);years=np.array([str(r.get('fiscal_year','')) for r in records])
  for keys in [industries,np.char.add(np.char.add(industries,'|'),years)]:
   for key in set(keys):
    mask=keys==key
    if mask.sum()>=20:p['peer'][str(key)]=[np.sort(v[np.isfinite(v)]).tolist() for v in x[mask].T]
 return p

def legacy_transform(records,s):
 x=predict.legacy.input_matrix(records,s['fields']);missing=np.isnan(x)
 # All-empty columns get a constant fitting-only representation and a flag.
 safe=np.where(np.isnan(x).all(axis=0)[None,:],0.,x)
 lower=np.nanquantile(safe,.01,axis=0);upper=np.nanquantile(safe,.99,axis=0)
 x=np.clip(x,lower,upper);median=np.nanmedian(np.clip(safe,lower,upper),axis=0)
 x=np.where(missing,median,x);indicators=np.flatnonzero(missing.any(axis=0)).tolist()
 x=np.concatenate([x,missing[:,indicators].astype(float)],axis=1);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale==0]=1.
 return (x-mean)/scale,dict(lower=lower.tolist(),upper=upper.tolist(),median=median.tolist(),indicators=indicators,mean=mean.tolist(),scale=scale.tolist())

def export_hgb(model,tr):
 trees=[]
 for stage in model._predictors:
  n=stage[0].nodes;assert not n['is_categorical'].any();threshold=n['num_threshold'].copy()
  assert not np.isnan(threshold).any() and not np.isneginf(threshold).any()
  threshold[np.isposinf(threshold)]=np.finfo(float).max
  trees.append(dict(left=n['left'].astype(int).tolist(),right=n['right'].astype(int).tolist(),feature=n['feature_idx'].astype(int).tolist(),threshold=threshold.tolist(),missing_left=n['missing_go_to_left'].astype(bool).tolist(),leaf=n['is_leaf'].astype(bool).tolist(),value=n['value'].tolist()))
 return dict(schema='cs330_native_hgb_v1',transform=tr,intercept=float(model._baseline_prediction[0,0]),trees=trees)

def fit_member(records,y,s):
 checkpoint()
 assert set(np.unique(y))=={0,1},'Fitting partition requires both supplied classes'
 if s['kind']=='hgb':
  tr=fit_transform(records,s);x=predict.transform(records,tr)
  with threadpool_limits(2):model=HistGradientBoostingClassifier(**s['params']).fit(x,y);native=model.predict_proba(x)[:,1]
  exported=export_hgb(model,tr)
 else:
  x,prep=legacy_transform(records,s);kind=s['kind'];constructor={'rf':RandomForestClassifier,'extra':ExtraTreesClassifier,'logistic':LogisticRegression,'svm':SVC,'hgb_legacy':HistGradientBoostingClassifier}[kind]
  with threadpool_limits(2):
   model=constructor(**s['params']).fit(x,y)
   native=1/(1+np.exp(-np.clip(model.decision_function(x),-700,700))) if kind=='svm' else model.predict_proba(x)[:,1]
  exported=dict(schema='cs330_cloud_parameters_v1',kind='boost' if kind=='hgb_legacy' else kind,features=s['fields'],preprocessing=prep)
  if kind=='logistic':exported.update(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
  elif kind=='svm':exported.update(schema='rbf_svm_rank_v1',support=model.support_vectors_.tolist(),dual=model.dual_coef_[0].tolist(),intercept=float(model.intercept_[0]),gamma=float(model._gamma))
  elif kind in ['rf','extra']:
   trees=[]
   for tree in model.estimators_:
    n=tree.tree_;v=n.value[:,0,:];trees.append(dict(left=n.children_left.tolist(),right=n.children_right.tolist(),feature=n.feature.tolist(),threshold=n.threshold.tolist(),leaf=(n.children_left==-1).tolist(),value=(v[:,1]/v.sum(axis=1)).tolist()))
   exported['trees']=trees
  else:
   exported.update(intercept=float(model._baseline_prediction[0,0]),trees=[])
   for stage in model._predictors:
    n=stage[0].nodes;exported['trees'].append(dict(left=n['left'].astype(int).tolist(),right=n['right'].astype(int).tolist(),feature=n['feature_idx'].astype(int).tolist(),threshold=np.nan_to_num(n['num_threshold'],posinf=np.finfo(float).max).tolist(),leaf=n['is_leaf'].astype(bool).tolist(),value=n['value'].tolist()))
 portable=predict.member_scores(records,exported);difference=float(np.max(np.abs(portable-native)))
 np.testing.assert_allclose(portable,native,rtol=0,atol=1e-12)
 return exported,difference

def fit_arm(records,y,groups,s):
 if s['kind']!='bag':
  model,error=fit_member(records,y,s);return dict(members=[model]),error
 members=[];errors=[];unique=np.unique(groups)
 for seed in s['bootstrap_seeds']:
  rng=np.random.default_rng(seed);sample=rng.choice(unique,size=len(unique),replace=True)
  indices=np.concatenate([np.flatnonzero(groups==group) for group in sample]);sub=[records[i] for i in indices]
  model,error=fit_member(sub,y[indices],dict(s,kind='hgb',params=dict(s['params'],random_state=seed)))
  members.append(model);errors.append(error)
 return dict(members=members),max(errors)

def recipe_scores(recipe,scored,ranked):
 values=ranked if recipe['aggregation']=='fixed_reference_rank' else scored
 return np.mean([values[name] for name in recipe['members']],axis=0)

def partition(records,y,groups,a,b):
 assert not set(groups[a])&set(groups[b]);fit=[records[i] for i in a];test=[records[i] for i in b]
 scored={};ranked={};errors=[]
 for s in specs():
  arm,error=fit_arm(fit,y[a],groups[a],s);ref=np.sort(predict.arm_scores(fit,arm));score=predict.arm_scores(test,arm)
  scored[s['name']]=score;ranked[s['name']]=predict.native.ecdf(score,ref);errors.append(error)
 return {v['name']:recipe_scores(v,scored,ranked) for v in recipes()},max(errors)

def grouped_cv(records,y,groups,folds,seed,log,prefix):
 scores={s['name']:np.zeros(len(y)) for s in recipes()};errors=[]
 for fold,(a,b) in enumerate(StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups),1):
  results,error=partition(records,y,groups,a,b);errors.append(error)
  for name,v in results.items():scores[name][b]=v
  log.append(dict(stage=prefix,fold=fold,fit_rows=len(a),score_rows=len(b),fit_groups=len(set(groups[a])),score_groups=len(set(groups[b])),group_overlap=0,parity_max_abs_difference=error))
  print('FOLD',prefix,fold,'of',folds,flush=True)
 return scores,max(errors)

def ap(y,v):return float(average_precision_score(y,v))
def paired_bootstrap(y,groups,a,b,draws=3000):
 rng=np.random.default_rng(20261203);unique,inverse=np.unique(groups,return_inverse=True);delta=[]
 for _ in range(draws):
  weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))[inverse]
  if not 0<np.sum(weights*y)<np.sum(weights):continue
  delta.append(float(np.mean([average_precision_score(y,x,sample_weight=weights)-average_precision_score(y,z,sample_weight=weights) for x,z in zip(a,b)])))
 return dict(draws=len(delta),lower_025=float(np.quantile(delta,.025)),upper_975=float(np.quantile(delta,.975)),scope='Paired whole-company bootstrap conditional on fixed nested OOF scores; historical adaptation and refitting uncertainty excluded')

def bundle(records,y,groups,recipe):
 components=[];parity=0.
 for name in recipe['members']:
  s=next(s for s in specs() if s['name']==name);arm,error=fit_arm(records,y,groups,s);parity=max(parity,error)
  components.append(dict(arm=arm,reference=np.sort(predict.arm_scores(records,arm)).tolist() if recipe['aggregation']=='fixed_reference_rank' else [],weight=1/len(recipe['members'])))
 return dict(schema='cs330_diverse_bundle_v1',aggregation=recipe['aggregation'],recipe=recipe['name'],components=components),parity

def main(data,out,dry=False,seconds=2400):
 global DEADLINE
 start=time.monotonic();DEADLINE=start+seconds;out=Path(out).resolve()
 if any(part in ['snapshot_release_v2','capacity_release','read-only','Account_CS_data','blind_submission'] for part in out.parts):raise ValueError('Protected output location')
 out.mkdir(parents=True,exist_ok=True)
 frames=[]
 for filename,digest in HASHES.items():
  path=Path(data)/filename;assert sha(path)==digest;frames.append(pd.read_csv(path,dtype={'observation_id':str,'CIK':str}))
 df=pd.concat(frames,ignore_index=True);assert len(df)==1586 and df.AAER_related.sum()==400 and df.CIK.nunique()==1028
 assert df.observation_id.is_unique and not df.duplicated(['CIK','fiscal_year']).any()
 records=df.to_dict('records');y=df.AAER_related.to_numpy();groups=df.CIK.to_numpy()
 if dry:
  # Small grouped fitting partitions exercise every family and missing-data route.
  dry_index=np.r_[np.flatnonzero(y==1)[:80],np.flatnonzero(y==0)[:120]]
  test_index=np.r_[np.flatnonzero(y==1)[80:88],np.flatnonzero(y==0)[120:127]]
  dry_records=[records[i] for i in dry_index];test=[records[i] for i in test_index]
  for s in specs():
   if s['kind']=='bag':s=dict(s,bootstrap_seeds=s['bootstrap_seeds'][:2])
   arm,error=fit_arm(dry_records,y[dry_index],groups[dry_index],s)
   score=predict.arm_scores(test,arm);np.testing.assert_allclose(predict.arm_scores(test[:1],arm),score[:1],rtol=0,atol=1e-12)
   altered=[dict(r,AAER_related=999,CIK='forbidden',ticker='forbidden') for r in test]
   np.testing.assert_array_equal(score,predict.arm_scores(altered,arm));print('PARITY',s['name'],error,flush=True)
  return
 protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),sources=HASHES,population=dict(rows=1586,positives=400,companies=1028),specifications=specs(),recipes=recipes(),outer_folds=5,outer_seeds=[20261231,20261237],inner_folds=3,full_selection_folds=5,full_selection_seed=20261301,primary='Mean of two full-population pooled AP values for nested selector minus matched P5_10, evaluated on identical company-held-out outer folds',selection='Highest pooled inner OOF AP, ties recipe name. Full-data five-fold inner CV selects final recipe. Outer arm metrics are descriptive; they never alter the fixed search or final selector.',rank_blend='Fixed training-score empirical CDF reference; never rank scored/test rows against one another',seed_bagging='Five whole-company bootstrap resamples; simple HGB seed changes separately diagnosed, no assumed diversity',boundaries='Competition only. Previously inspected train+validation; no untouched holdout claim. No blind inputs, hidden labels or leaderboard requests. No project artifact or operating cutoff modified. No guarantee of maximum achievable/public/private AP.',time_budget_seconds=seconds,versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__))
 assert not (out/'protocol.json').exists(),'New run directory required; do not overwrite evidence';save(out/'protocol.json',protocol)
 # Diagnose actual seed diversity before spending on it; no new selection rule.
 s=specs()[0];m1,e1=fit_arm(records,y,groups,s);m2,e2=fit_arm(records,y,groups,dict(s,params=dict(s['params'],random_state=43)))
 seed_difference=float(np.max(np.abs(predict.arm_scores(records,m1)-predict.arm_scores(records,m2))))
 save(out/'seed_diagnostic.json',dict(max_abs_difference=seed_difference,meaning='Seed-only fitting is not assumed to diversify the HGB. Company bootstrap supplies actual sample variation.'))
 del m1,m2
 arrays={v['name']:np.zeros((2,len(y))) for v in recipes()};nested=np.zeros((2,len(y)));selections=[];log=[]
 for repeat,seed in enumerate(protocol['outer_seeds']):
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(df,y,groups),1):
   assert not set(groups[a])&set(groups[b]);subset=[records[i] for i in a]
   inner,error=grouped_cv(subset,y[a],groups[a],3,seed+fold,log,f'outer{repeat+1}_{fold}_inner')
   best=min(inner,key=lambda name:(-ap(y[a],inner[name]),name))
   outer,error2=partition(records,y,groups,a,b)
   for name,values in outer.items():arrays[name][repeat,b]=values
   nested[repeat,b]=outer[best]
   selections.append(dict(repeat=repeat+1,outer_fold=fold,selected_recipe=best,inner_pooled_ap=ap(y[a],inner[best]),outer_score_rows=len(b),outer_groups=len(set(groups[b])),fit_score_group_overlap=0,parity_max_abs_difference=max(error,error2)))
   save(out/'nested_selections.json',selections);save(out/'fold_audit.json',log)
   np.savez_compressed(out/'partial_oof.npz',nested=nested,**arrays)
   print('OUTER',repeat+1,fold,'SELECT',best,flush=True)
 full,error=grouped_cv(records,y,groups,5,protocol['full_selection_seed'],log,'full_selection')
 best=min(full,key=lambda name:(-ap(y,full[name]),name))
 summary=[]
 for name,values in arrays.items():summary.append(dict(recipe=name,mean_outer_pooled_ap=float(np.mean([ap(y,v) for v in values])),mean_outer_auroc=float(np.mean([roc_auc_score(y,v) for v in values])),full_selection_pooled_ap=ap(y,full[name])))
 pd.DataFrame(summary).sort_values('mean_outer_pooled_ap',ascending=False).to_csv(out/'summary.csv',index=False)
 interval=paired_bootstrap(y,groups,nested,arrays['P5_10']);gain=float(np.mean([ap(y,v) for v in nested])-np.mean([ap(y,v) for v in arrays['P5_10']]))
 auc_nested=float(np.mean([roc_auc_score(y,v) for v in nested]));auc_base=float(np.mean([roc_auc_score(y,v) for v in arrays['P5_10']]))
 promoted=bool(interval['lower_025']>0 and auc_nested>=auc_base)
 result=dict(completed=True,selected_final_recipe=best,nested_selector_mean_pooled_ap=float(np.mean([ap(y,v) for v in nested])),matched_P5_10_mean_pooled_ap=float(np.mean([ap(y,v) for v in arrays['P5_10']])),nested_ap_gain=gain,nested_auroc=auc_nested,baseline_auroc=auc_base,paired_interval=interval,conditional_improvement_gate_passed=promoted,seed_only_max_abs_difference=seed_difference,elapsed_seconds=time.monotonic()-start,submission_status='Local preparation only; no website submission authorized for this run',interpretation='Conditional nested evidence for a fixed finite selection procedure. No unknown AP ceiling, public-score forecast, private gain or proof of absence of leakage from all historical work is inferred.')
 np.savez_compressed(out/'oof_scores.npz',nested_selector=nested,**arrays);np.savez_compressed(out/'full_selection_oof.npz',**full)
 pd.DataFrame(dict(observation_id=df.observation_id,CIK=groups,AAER_related=y)).to_csv(out/'oof_population.csv',index=False)
 save(out/'fold_audit.json',log);save(out/'result.json',result)
 packages=[]
 for name in dict.fromkeys([best,'rank_three','P5_10']):
  recipe=next(v for v in recipes() if v['name']==name);model,parity=bundle(records,y,groups,recipe)
  mp=out/'model.json';mp.write_text(json.dumps(model,separators=(',',':'),allow_nan=False)+'\n')
  inp=out/'interface_probe.csv';output=out/'interface_predictions.csv';pd.DataFrame(records[:80]).drop(columns=['AAER_related','CIK','ticker','company_name'],errors='ignore').to_csv(inp,index=False)
  before=time.monotonic();predict.run(inp,mp,output);elapsed=time.monotonic()-before
  expected=predict.probabilities(records[:80],model);actual=pd.read_csv(output).predicted_probability.to_numpy();np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
  np.testing.assert_allclose(predict.probabilities(records[:1],model),expected[:1],rtol=0,atol=1e-12)
  package=out/('Candidate_'+name+'.zip')
  with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
   for filename in ['predict.py','native_predict.py','legacy_predict.py']:z.write(HERE/filename,filename)
   z.write(mp,'model.json')
  packages.append(dict(recipe=name,path=package.name,sha256=sha(package),parity_max_abs_difference=parity,interface_probe_rows=80,interface_seconds=elapsed,training_rows=1586,status='Prepared locally, not submitted; evidence gate '+('passed' if promoted and name==best else 'not established for this individual package')))
 save(out/'packages.json',packages);result['elapsed_seconds']=time.monotonic()-start;save(out/'result.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--dry-run',action='store_true');p.add_argument('--seconds',type=int,default=2400);a=p.parse_args();main(a.data,a.out,a.dry_run,a.seconds)
