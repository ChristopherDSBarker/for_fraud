"""Independently recompute saved ranking experiment evidence; no model fitting.

Native boosters need their recorded runtime for inference. This local verifier
checks exported bytes and saved scores without loading pickle or blind inputs.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score as AP,roc_auc_score as AUC
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(root):
 root=Path(root).resolve();inventory=json.loads((root/'archive_inventory.json').read_text())
 for n,h in inventory.items():
  p=(root/n).resolve();assert root in p.parents and sha(p)==h,n
 assert sha(root/'run.py')==sha(HERE/'run.py');r=root/'results';protocol=json.loads((r/'protocol.json').read_text());result=json.loads((r/'result.json').read_text());assert result['completed']
 frames=[]
 for n,h in protocol['source_hashes'].items():
  path=PROJECT/'Account_CS_data'/n;assert sha(path)==h;frames.append(pd.read_csv(path,dtype={'CIK':str,'observation_id':str}))
 frame=pd.concat(frames,ignore_index=True);y=frame.AAER_related.to_numpy();g=frame.CIK.to_numpy();pop=pd.read_csv(r/'population.csv',dtype={'CIK':str,'observation_id':str});assert pop.observation_id.tolist()==frame.observation_id.tolist();np.testing.assert_array_equal(pop.AAER_related,y)
 scores=np.load(r/'outer_scores.npz');summary=pd.read_csv(r/'summary.csv').set_index('recipe');selected=json.loads((r/'nested_selection.json').read_text());assert len(selected)==10;names=set(protocol['recipes'])|{'nested_selector'};assert set(scores.files)==set(summary.index)==names
 folds=[]
 for rep in range(2):
  seen=[]
  for record in [v for v in selected if v['repeat']==rep]:
   b=np.array(record['test_indices']);seen+=b.tolist();folds.append((rep,record['fold'],b));inner=record['inner'];assert min(inner,key=lambda k:(-inner[k],k))==record['selected'];np.testing.assert_array_equal(scores['nested_selector'][rep,b],scores[record['selected']][rep,b])
  assert sorted(seen)==list(range(len(frame)))
 audits=json.loads((r/'fold_audit.json').read_text());assert len(audits)==53
 source=frame.set_index('observation_id');known=set(source.index)
 for a in audits:
  fit=a['fit_ids'];test=a['test_ids'];assert set(fit)<=known and set(test)<=known and not set(fit)&set(test);assert len(fit)==a['fit_rows'] and len(test)==a['test_rows'];assert not set(source.loc[fit,'CIK'])&set(source.loc[test,'CIK']);assert a['group_overlap']==0
  if a['label'].startswith('time-outer'):
   assert source.loc[fit,'fiscal_year'].max()<source.loc[test,'fiscal_year'].min()
 temporal=json.loads((r/'temporal.json').read_text());assert [t['year'] for t in temporal]==[2017,2018]
 for t in temporal:
  z=np.load(r/f"temporal_{t['year']}.npz");b=z['indices'];assert frame.fiscal_year.iloc[b].eq(t['year']).all()
  for k in names:np.testing.assert_allclose([AP(y[b],z[k]),AUC(y[b],z[k])],[t['metrics'][k]['ap'],t['metrics'][k]['auroc']],rtol=0,atol=1e-12)
 for k in names:
  z=scores[k];assert z.shape==(2,1586) and np.isfinite(z).all()
  actual=[np.mean([AP(y[b],z[rep,b]) for rep,fold,b in folds]),np.mean([AUC(y[b],z[rep,b]) for rep,fold,b in folds]),np.mean([AP(y,v) for v in z]),np.mean([t['metrics'][k]['ap'] for t in temporal])]
  np.testing.assert_allclose(actual,summary.loc[k,['mean_outer_fold_ap','mean_outer_fold_auroc','secondary_mean_pooled_ap','mean_temporal_ap']].to_numpy(float),rtol=0,atol=1e-12)
 sys.path.insert(0,str(HERE));import run as research
 recomputed={ref:research.bootstrap(y,g,scores['nested_selector'],scores[ref],folds,draws=4000) for ref in ['P5_10','prob_bag']}
 for ref,v in recomputed.items():np.testing.assert_allclose([v['lower_familywise'],v['upper_975']],[result['paired_intervals'][ref]['lower_familywise'],result['paired_intervals'][ref]['upper_975']],rtol=0,atol=1e-12)
 gate=all(recomputed[ref]['lower_familywise']>0 and summary.loc['nested_selector','mean_outer_fold_auroc']>=summary.loc[ref,'mean_outer_fold_auroc'] and summary.loc['nested_selector','mean_temporal_ap']>=summary.loc[ref,'mean_temporal_ap'] for ref in recomputed);assert gate==result['gate_passed']
 full=json.loads((r/'full_selection.json').read_text());assert min(full,key=lambda k:(-full[k],k))==result['selected_final_recipe']
 protected=json.loads((PROJECT/'development_diagnostics/cloud_trials_20261203/protected_baseline.json').read_text());assert all(sha(PROJECT/n)==h for n,h in protected.items())
 return dict(passed=True,recipe_score_sets_recomputed=len(names),grouped_fold_records_verified=len(audits),outer_folds=10,temporal_years=[2017,2018],source_rows=len(frame),primary_selector_ap=float(summary.loc['nested_selector','mean_outer_fold_ap']),matched_baselines={ref:float(summary.loc[ref,'mean_outer_fold_ap']) for ref in recomputed},paired_intervals=recomputed,gate_passed=bool(gate),selected_final_recipe=result['selected_final_recipe'],protected_files_unchanged=len(protected),native_pickle_loaded=False,models_fitted=False,blind_features_or_labels_read=False,scope='Saved development evidence only. Pooled selector scores may mix scales; mean-fold AP is primary. No public-performance or maximum-ceiling claim.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);a=p.parse_args();print(json.dumps(verify(a.evidence),indent=2))
