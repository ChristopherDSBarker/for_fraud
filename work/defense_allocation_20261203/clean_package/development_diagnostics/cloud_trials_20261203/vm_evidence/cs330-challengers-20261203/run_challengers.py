"""150 fixed train-only challengers in five passes. No leaderboard input or frozen writes."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,hashlib,json,time,platform,zipfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits
import predict,legacy_trials
HERE=Path(__file__).resolve().parent
SHA='75a6c92670ec336dc8509e81e670daebeebbe6d7d06c2ce9920a3843fd611441'
SEEDS=[42,43,44,45,46]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def specs():
 rng=np.random.default_rng(20261203);result=[]
 for batch in range(1,6):
  seen=set()
  for j in range(30):
   while True:
    params=dict(learning_rate=float(rng.choice([.02,.03,.05,.08])),max_iter=int(rng.choice([150,250,400])),max_leaf_nodes=int(rng.choice([3,7,15])),max_depth=int(rng.choice([2,3,4])),min_samples_leaf=int(rng.choice([15,25,40,60])),l2_regularization=float(rng.choice([.3,1,3,10,30])),class_weight=None if j%2 else 'balanced',early_stopping=False,random_state=42)
    key=json.dumps(params,sort_keys=True)
    if key not in seen:seen.add(key);break
   fields=list(predict.BASE);mode='raw';indicators=batch!=1
   if batch==3:mode='peer'
   if batch==4:fields+=[['cfo_to_net_income','leverage_change','gross_margin_change','receivables_growth','inventory_growth'][j//6]]
   if batch==5:
    mode='quantile' if j<15 else 'peer'
    fields+=['revenue','leverage','gross_margin_change'] if j%2 else ['receivables_to_revenue','inventory_to_sales']
   result.append(dict(trial=f'P{batch}_{j+1:02}',batch=batch,fields=fields,mode=mode,indicators=indicators,params=params))
 return result

def fit_transform(records,s):
 x=predict.matrix(records,s['fields']);p={k:s[k] for k in ['fields','mode','indicators']}
 p['global']=[np.sort(v[np.isfinite(v)]).tolist() for v in x.T];p['peer']={}
 if s['mode']=='peer':
  groups={str(r.get('industry','')) for r in records}
  for key in groups:
   ix=np.array([str(r.get('industry',''))==key for r in records])
   if ix.sum()>=20:p['peer'][key]=[np.sort(v[np.isfinite(v)]).tolist() for v in x[ix].T]
 return p

def export(model,transform):
 trees=[]
 for stage in model._predictors:
  t=stage[0].nodes
  if t['is_categorical'].any():raise ValueError('Unexpected categorical split')
  trees.append(dict(left=t['left'].astype(int).tolist(),right=t['right'].astype(int).tolist(),feature=t['feature_idx'].astype(int).tolist(),threshold=t['num_threshold'].tolist(),missing_left=t['missing_go_to_left'].astype(bool).tolist(),leaf=t['is_leaf'].astype(bool).tolist(),value=t['value'].tolist()))
 return dict(schema='cs330_native_hgb_v1',transform=transform,intercept=float(model._baseline_prediction[0,0]),trees=trees)

def weighted_ap(y,s,w):
 order=np.argsort(-s,kind='stable');y=y[order];s=s[order];w=w[:,order]
 ends=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
 tp=np.cumsum(w*y,axis=1)[:,ends];n=np.cumsum(w,axis=1)[:,ends]
 hits=np.diff(np.c_[np.zeros(len(w)),tp],axis=1)
 return np.sum(np.divide(tp,n,out=np.zeros_like(tp),where=n>0)*hits,axis=1)/np.maximum(tp[:,-1],1)

def intervals(y,groups,candidate,baseline,draws=6000):
 # Paired CIK bootstrap conditional on fixed fitted OOF predictions.
 # Bonferroni one-sided alpha .05/150 controls the declared finite search only.
 unique,inverse=np.unique(groups,return_inverse=True);rng=np.random.default_rng(20261203)
 deltas=[]
 for offset in range(0,draws,100):
  weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=min(100,draws-offset))[:,inverse].astype(float)
  delta=np.zeros(len(weights))
  for repeat in range(5):delta+=weighted_ap(y,candidate[repeat],weights)-weighted_ap(y,baseline[repeat],weights)
  deltas.extend(delta/5)
 return float(np.quantile(deltas,.05/150)),float(np.quantile(deltas,.975))

def main(data,out,batch,dry=False):
 data=Path(data);out=Path(out).resolve()
 if any(n in out.parts for n in ['Account_CS_data','read-only','snapshot_release_v2','capacity_release','blind_submission','capacity_blind_submission']):raise ValueError('Protected output')
 out.mkdir(parents=True,exist_ok=True)
 if sha(data)!=SHA:raise ValueError('Training hash differs')
 df=pd.read_csv(data,dtype={'observation_id':str,'CIK':str});records=df.to_dict('records');y=df.AAER_related.to_numpy();groups=df.CIK.to_numpy();n=len(df)
 if n!=1309 or y.sum()!=324:raise ValueError('Unexpected training population')
 protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),specifications=specs(),training_sha256=SHA,seeds=SEEDS,folds=5,repeats=5,primary_metric='Mean of five pooled 1309-row OOF APs; mean-fold AP also saved',selection='Highest development AP per 30-trial pass; gate adjusted conditional paired CIK bootstrap lower bound >0 against B29 AND frozen-spec forest; mean AUROC must not decrease against either. At most one candidate per pass, at most five submissions.',confidence='6000 CIK bootstrap draws, one-sided .05/150 lower percentile; conditional on fitted OOF scores. Historical adaptation, retraining and future distribution uncertainty excluded; no public-performance guarantee.',boundaries='Only official train.csv; all 150 specs fixed before execution; no public feedback into search; no validation/blind access; project models unchanged.',versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__))
 pp=out/'protocol.json'
 if pp.exists():assert json.loads(pp.read_text())['specifications']==protocol['specifications']
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 folds=[]
 for r,seed in enumerate(SEEDS):
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(df,y,groups)):
   assert not set(groups[a])&set(groups[b]);folds.append((r,fold,a,b))
 if dry:
  s=specs()[0];a,b=folds[0][2:];tr=fit_transform([records[i] for i in a],s);x=predict.transform(records,tr)
  with threadpool_limits(1):m=HistGradientBoostingClassifier(**dict(s['params'],max_iter=10)).fit(x[a],y[a]);native=m.predict_proba(x)[:,1]
  exported=export(m,tr);portable=predict.probabilities(records,exported)
  np.testing.assert_allclose(portable,native,rtol=0,atol=1e-12)
  # One-row scoring must equal batch scoring, including missing paths.
  np.testing.assert_allclose(predict.probabilities(records[:1],exported),portable[:1],rtol=0,atol=1e-12)
  print('DRY_PASS',float(np.max(np.abs(portable-native))),flush=True);return
 # Fixed baseline predictions are recomputed on exactly these shared folds/runtime.
 baseline_path=out/'baselines.npz'
 if baseline_path.exists():
  z=np.load(baseline_path);baselines={key:z[key] for key in z.files}
 else:
  baselines={name:np.zeros((5,n)) for name in ['B29','frozen_forest']}
  bspec=legacy_trials.specifications()['B'][28];fspec=dict(kind='rf',block='four',params=dict(n_estimators=200,max_depth=6,min_samples_leaf=10,max_features='sqrt'))
  for name,s in [('B29',bspec),('frozen_forest',fspec)]:
   x=pd.DataFrame(legacy_trials.predict.input_matrix(records,legacy_trials.BLOCKS[s['block']]))
   for r,f,a,b in folds:
    with threadpool_limits(1):m=legacy_trials.build(s).set_params(**({'model__n_jobs':1} if name=='frozen_forest' else {})).fit(x.iloc[a],y[a]);baselines[name][r,b]=m.predict_proba(x.iloc[b])[:,1]
   print('BASELINE',name,[average_precision_score(y,v) for v in baselines[name]],flush=True)
  np.savez_compressed(baseline_path,**baselines)
 folder=out/f'pass_{batch}';folder.mkdir(exist_ok=True);summary=[]
 for s in [v for v in specs() if v['batch']==batch]:
  path=folder/(s['trial']+'.npz');scores=np.zeros((5,n));fm=[];start=time.monotonic()
  if path.exists():scores=np.load(path)['scores']
  else:
   for r,f,a,b in folds:
    tr=fit_transform([records[i] for i in a],s);x=predict.transform(records,tr)
    with threadpool_limits(1):m=HistGradientBoostingClassifier(**s['params']).fit(x[a],y[a]);scores[r,b]=m.predict_proba(x[b])[:,1]
    fm.append(dict(trial=s['trial'],repeat=r+1,fold=f+1,ap=average_precision_score(y[b],scores[r,b]),auroc=roc_auc_score(y[b],scores[r,b])))
   np.savez_compressed(path,scores=scores);pd.DataFrame(fm).to_csv(folder/(s['trial']+'_folds.csv'),index=False)
  ap=float(np.mean([average_precision_score(y,v) for v in scores]));auc=float(np.mean([roc_auc_score(y,v) for v in scores]));row=dict(trial=s['trial'],ap=ap,auroc=auc,seconds=time.monotonic()-start)
  summary.append(row);pd.DataFrame(summary).to_csv(folder/'summary.csv',index=False);print('TRIAL',batch,len(summary),json.dumps(row),flush=True)
 best=max(summary,key=lambda v:(v['ap'],v['trial']));s=next(v for v in specs() if v['trial']==best['trial']);scores=np.load(folder/(s['trial']+'.npz'))['scores'];comparisons={};gate=True
 for name,base in baselines.items():
  base_ap=float(np.mean([average_precision_score(y,v) for v in base]));base_auc=float(np.mean([roc_auc_score(y,v) for v in base]));gain=best['ap']-base_ap
  lo,hi=intervals(y,groups,scores,base) if gain>0 else (None,None)
  ok=lo is not None and lo>0 and best['auroc']>=base_auc;gate=gate and ok
  comparisons[name]=dict(baseline_ap=base_ap,baseline_auroc=base_auc,ap_gain=gain,adjusted_lower=lo,upper_975=hi,gate=ok)
 receipt=dict(batch=batch,trials_completed=30,fold_fits=750,best=best,comparisons=comparisons,eligible_for_submission=bool(gate),specification=s,frozen_models_changed=False,blind_data_opened=False,completed_utc=datetime.now(timezone.utc).isoformat())
 if gate:
  tr=fit_transform(records,s);x=predict.transform(records,tr)
  with threadpool_limits(1):m=HistGradientBoostingClassifier(**s['params']).fit(x,y);native=m.predict_proba(x)[:,1]
  model=export(m,tr);portable=predict.probabilities(records,model);error=float(np.max(np.abs(native-portable)));assert error<=1e-12
  mp=folder/'model.json';mp.write_text(json.dumps(model,separators=(',',':'),allow_nan=False)+'\n')
  df.drop(columns=['AAER_related','CIK','ticker','company_name'],errors='ignore').to_csv(folder/'interface_probes.csv',index=False)
  start=time.monotonic();predict.run(folder/'interface_probes.csv',mp,folder/'interface_predictions.csv');receipt['interface_seconds']=time.monotonic()-start;receipt['parity_max_abs_difference']=error
  with zipfile.ZipFile(folder/f'Team5_Pass{batch}_Submission.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(HERE/'predict.py','predict.py');z.write(mp,'model.json')
  receipt['package_sha256']=sha(folder/f'Team5_Pass{batch}_Submission.zip')
 (folder/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');print('PASS_COMPLETE',json.dumps(receipt),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--batch',type=int,choices=range(1,6),default=1);p.add_argument('--dry-run',action='store_true');a=p.parse_args();main(a.data,a.out,a.batch,a.dry_run)
