"""Recompute saved VM results and test extracted scoring packages locally.

This verifier reads only official train/validation data and the downloaded run.
It never opens blind inputs, queries the leaderboard or fits any classifier.
"""
import argparse,hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(root):
 root=Path(root);inventory=json.loads((root/'archive_inventory.json').read_text());
 for name,digest in inventory['files'].items():
  path=(root/name).resolve();assert root.resolve() in path.parents and sha(path)==digest
 assert sha(root/'run.py')==sha(HERE/'run.py')
 folder=root/'results';protocol=json.loads((folder/'protocol.json').read_text());result=json.loads((folder/'result.json').read_text());assert result['completed']
 data=[]
 for name,digest in protocol['sources'].items():
  assert name in ['train.csv','validation.csv'];p=PROJECT/'Account_CS_data'/name;assert sha(p)==digest
  data.append(pd.read_csv(p,dtype={'observation_id':str,'CIK':str}))
 frame=pd.concat(data,ignore_index=True);y=frame.AAER_related.to_numpy();groups=frame.CIK.to_numpy()
 pop=pd.read_csv(folder/'oof_population.csv',dtype={'observation_id':str,'CIK':str})
 assert pop.observation_id.tolist()==frame.observation_id.tolist() and pop.CIK.tolist()==groups.tolist()
 np.testing.assert_array_equal(pop.AAER_related,y);assert len(y)==1586 and y.sum()==400
 z=np.load(folder/'oof_scores.npz');full=np.load(folder/'full_selection_oof.npz');summary=pd.read_csv(folder/'summary.csv').set_index('recipe')
 names=[r['name'] for r in protocol['recipes']];assert len(names)==18 and set(names)==set(summary.index)==set(full.files)
 for name in names:
  scores=z[name];assert scores.shape==(2,1586) and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
  ap=float(np.mean([average_precision_score(y,v) for v in scores]));auc=float(np.mean([roc_auc_score(y,v) for v in scores]));inner=float(average_precision_score(y,full[name]))
  np.testing.assert_allclose([ap,auc,inner],summary.loc[name,['mean_outer_pooled_ap','mean_outer_auroc','full_selection_pooled_ap']].to_numpy(float),rtol=0,atol=1e-12)
 selected=min(names,key=lambda n:(-average_precision_score(y,full[n]),n));assert selected==result['selected_final_recipe']
 selections=json.loads((folder/'nested_selections.json').read_text());assert len(selections)==10
 membership=pd.read_csv(folder/'outer_fold_membership.csv',dtype={'observation_id':str,'CIK':str})
 assert len(membership)==2*len(frame)
 for repeat,seed in enumerate(protocol['outer_seeds']):
  seen=[]
  for fold in range(1,6):
   held=membership[(membership['repeat']==repeat+1)&(membership['fold']==fold)]
   b=np.flatnonzero(frame.observation_id.isin(held.observation_id).to_numpy());a=np.setdiff1d(np.arange(len(frame)),b)
   seen.extend(b.tolist())
   assert len(held)==len(b) and dict(zip(held.observation_id,held.CIK))==dict(zip(frame.observation_id.iloc[b],groups[b]))
   assert not set(groups[a])&set(groups[b]);record=next(v for v in selections if v['repeat']==repeat+1 and v['outer_fold']==fold)
   assert len(b)==record['outer_score_rows'] and len(set(groups[b]))==record['outer_groups'] and record['fit_score_group_overlap']==0
   np.testing.assert_array_equal(z['nested_selector'][repeat,b],z[record['selected_recipe']][repeat,b])
  assert sorted(seen)==list(range(len(frame)))
 nested_ap=float(np.mean([average_precision_score(y,v) for v in z['nested_selector']]));base_ap=float(np.mean([average_precision_score(y,v) for v in z['P5_10']]))
 np.testing.assert_allclose([nested_ap,base_ap,nested_ap-base_ap],[result['nested_selector_mean_pooled_ap'],result['matched_P5_10_mean_pooled_ap'],result['nested_ap_gain']],rtol=0,atol=1e-12)
 folds=json.loads((folder/'fold_audit.json').read_text());assert len(folds)==35 and all(v['group_overlap']==0 for v in folds)
 assert max(v['parity_max_abs_difference'] for v in selections+folds)<=1e-12
 # Recompute conditional paired uncertainty from the exact nested-score arrays.
 import run as research
 interval=research.paired_bootstrap(y,groups,z['nested_selector'],z['P5_10'],draws=3000)
 np.testing.assert_allclose([interval['lower_025'],interval['upper_975']],[result['paired_interval']['lower_025'],result['paired_interval']['upper_975']],rtol=0,atol=1e-12)
 packages=json.loads((folder/'packages.json').read_text());package_checks=[]
 for record in packages:
  package=folder/record['path'];assert package.parent==folder and sha(package)==record['sha256']
  with tempfile.TemporaryDirectory(prefix='cs330-diverse-check-') as temp:
   temp=Path(temp)
   with zipfile.ZipFile(package) as archive:
    assert set(archive.namelist())=={'predict.py','native_predict.py','legacy_predict.py','model.json'}
    for name in ['predict.py','native_predict.py','legacy_predict.py']:assert hashlib.sha256(archive.read(name)).hexdigest()==sha(HERE/name)
    archive.extractall(temp)
   features=frame.drop(columns=['AAER_related','CIK','ticker','company_name'],errors='ignore');inp=temp/'input.csv';out=temp/'scores.csv';features.to_csv(inp,index=False)
   subprocess.run([sys.executable,'-B',str(temp/'predict.py'),'--input',str(inp),'--model',str(temp/'model.json'),'--output',str(out)],check=True,capture_output=True)
   scored=pd.read_csv(out,dtype={'observation_id':str});assert scored.columns.tolist()==['observation_id','predicted_probability']
   assert scored.observation_id.tolist()==frame.observation_id.tolist() and scored.predicted_probability.between(0,1).all()
   # The first row must be unchanged when scored without the rest of the batch.
   features.iloc[:1].to_csv(inp,index=False)
   subprocess.run([sys.executable,'-B',str(temp/'predict.py'),'--input',str(inp),'--model',str(temp/'model.json'),'--output',str(out)],check=True,capture_output=True)
   np.testing.assert_allclose(pd.read_csv(out).predicted_probability.iloc[0],scored.predicted_probability.iloc[0],rtol=0,atol=1e-12)
   package_checks.append(dict(recipe=record['recipe'],sha256=record['sha256'],interface_rows=1586,batch_independent=True))
 protected=json.loads((PROJECT/'development_diagnostics/cloud_trials_20261203/protected_baseline.json').read_text());assert all(sha(PROJECT/name)==digest for name,digest in protected.items())
 return dict(passed=True,metric_arms_recomputed=18,nested_outer_folds_verified=10,inner_and_full_fold_records_verified=35,population_rows=1586,positive_rows=400,company_count=1028,selected_final_recipe=selected,nested_selector_ap=nested_ap,matched_P5_10_ap=base_ap,ap_gain=nested_ap-base_ap,paired_interval=interval,conditional_gate=result['conditional_improvement_gate_passed'],packages=package_checks,protected_files_unchanged=len(protected),models_fitted=False,blind_inputs_or_labels_read=False,leaderboard_submissions=0,scope='Saved grouped development evidence only; no public/private performance guarantee or untouched historical test claim')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);a=p.parse_args();print(json.dumps(verify(a.evidence),indent=2))
