"""Refit the five saved AP leaders on training data only, export and check them.

This is the user's December 3 request to submit five exploratory candidates.
It does not change the original promotion protocol or claim its gate passed.
No hidden/public feedback selects these five or changes their specifications.
Only the original training CSV is opened; sealed project artifacts are checked.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,hashlib,zipfile,tempfile,time,subprocess
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'development_diagnostics/cloud_trials_20261203'
sys.path.insert(0,str(SRC))
import run_challengers as r
import predict
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent
protected=json.loads((SRC/'protected_baseline.json').read_text())
def check_frozen():
 assert all(r.sha(ROOT/n)==h for n,h in protected.items())
check_frozen()
data=ROOT/'Account_CS_data/train.csv';assert r.sha(data)==r.SHA
frame=pd.read_csv(data,dtype={'observation_id':str,'CIK':str})
assert len(frame)==1309 and frame.AAER_related.sum()==324
records=frame.to_dict('records');y=frame.AAER_related.to_numpy()
leaders=pd.read_csv(SRC/'all_150_trial_metrics.csv').sort_values(['ap','trial'],ascending=[False,True]).head(5)
receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),selection='Five largest saved mean pooled training OOF AP values among the fixed 150 challengers, ties by trial ID. Selection fixed before any new public feedback.',prior_gate='All five remain exploratory: the original multiplicity-adjusted promotion gate was not passed. User explicitly requested five competition submissions on December 3; original research receipts are unchanged.',fit_population='Original 1309 training rows only; no validation or blind inputs opened',training_sha256=r.SHA,protected_files=len(protected),candidates=[])
previous=json.loads((OUT/'Submission_Results.json').read_text()) if (OUT/'Submission_Results.json').exists() else None
if previous:receipt=previous
for rank,row in enumerate(leaders.to_dict('records'),1):
 if any(v['trial']==row['trial'] for v in receipt['candidates']):
  item=next(v for v in receipt['candidates'] if v['trial']==row['trial']);assert r.sha(OUT/item['package'])==item['package_sha256'];continue
 s=next(v for v in r.specs() if v['trial']==row['trial'])
 tr=r.fit_transform(records,s);x=predict.transform(records,tr)
 with threadpool_limits(1):
  model=HistGradientBoostingClassifier(**s['params']).fit(x,y)
  native=model.predict_proba(x)[:,1]
 exported=r.export(model,tr)
 # A +infinity split routes all finite values left and NaNs separately.
 # JSON uses the greatest finite float for identical inference on sanitized inputs.
 infinity_splits=0
 for tree in exported['trees']:
  for i,value in enumerate(tree['threshold']):
   if not np.isfinite(value):
    assert value==float('inf'),'Unexpected nonfinite threshold'
    tree['threshold'][i]=float(np.finfo(float).max);infinity_splits+=1
 portable=predict.probabilities(records,exported)
 error=float(np.max(np.abs(native-portable)));assert error<=1e-12
 # Exercise missing routes, unseen industry fallback, extremes, and batch independence.
 probes=[]
 for i in range(60):
  v=dict(records[i]);v['observation_id']='CHECK%04d'%i
  for j,f in enumerate(s['fields']):
   if (i+j)%4==0:v[f]=None
   elif (i+j)%11==0:v[f]=(-1 if i%2 else 1)*1e18
  if i%3==0:v['industry']='unseen'
  probes.append(v)
 with threadpool_limits(1):expected=model.predict_proba(predict.transform(probes,tr))[:,1]
 actual=predict.probabilities(probes,exported)
 probe_error=float(np.max(np.abs(actual-expected)));assert probe_error<=1e-12
 np.testing.assert_allclose(predict.probabilities(probes[:1],exported),actual[:1],rtol=0,atol=1e-12)
 package=OUT/('Team5_'+s['trial']+'_Submission.zip')
 assert not package.exists(),'Do not overwrite prepared package'
 with tempfile.TemporaryDirectory(prefix='cs330-top5-') as tmp:
  tmp=Path(tmp);mp=tmp/'model.json';mp.write_text(json.dumps(exported,separators=(',',':'),allow_nan=False)+'\n')
  # Probe the exact documented CLI using features without identifiers or labels.
  inp=tmp/'input.csv';pred=tmp/'predictions.csv'
  pd.DataFrame(probes).drop(columns=['AAER_related','CIK','ticker','company_name'],errors='ignore').to_csv(inp,index=False)
  start=time.monotonic()
  subprocess.run([sys.executable,str(SRC/'predict.py'),'--input',str(inp),'--model',str(mp),'--output',str(pred)],check=True,capture_output=True)
  seconds=time.monotonic()-start
  result=pd.read_csv(pred)
  assert result.columns.tolist()==['observation_id','predicted_probability']
  assert result.observation_id.tolist()==[v['observation_id'] for v in probes]
  np.testing.assert_allclose(result.predicted_probability,actual,rtol=0,atol=1e-12)
  assert result.predicted_probability.between(0,1).all()
  with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
   z.write(SRC/'predict.py','predict.py');z.write(mp,'model.json')
  item=dict(positive_infinity_thresholds_encoded_as_max_float=infinity_splits,rank=rank,trial=s['trial'],saved_oof_ap=row['ap'],saved_oof_auroc=row['auroc'],specification=s,package=package.name,package_sha256=r.sha(package),predict_sha256=r.sha(SRC/'predict.py'),model_sha256=r.sha(mp),training_parity_max_abs_difference=error,missing_extreme_probe_max_abs_difference=probe_error,interface_probe_rows=len(probes),interface_seconds=seconds,public_status='not yet uploaded')
 receipt['candidates'].append(item)
 (OUT/'Submission_Results.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(s['trial'],'AP',row['ap'],'parity',error,'probe parity',probe_error,flush=True)
check_frozen()
print('Five ZIP packages verified; all protected hashes unchanged.',flush=True)
