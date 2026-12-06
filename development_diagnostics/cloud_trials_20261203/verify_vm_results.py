"""Recompute all completed VM trial AP/AUROC from saved OOF arrays; never fit."""
import argparse,hashlib,json
from pathlib import Path
import sys
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0, str(ROOT))
from reproducibility.verify_saved_work import verify_protected_file

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(evidence):
 evidence=Path(evidence);results=evidence/'results'
 protocol=json.loads((results/'protocol.json').read_text())
 data=ROOT/'Account_CS_data/train.csv'
 if sha(data)!=protocol['training_sha256']:raise ValueError('Training fingerprint differs')
 frame=pd.read_csv(data);y=frame.AAER_related.to_numpy();rows=[];counts=[]
 baseline=np.load(results/'baselines.npz')
 for name in baseline.files:
  x=baseline[name]
  if x.shape!=(5,len(y)):raise ValueError('Baseline population differs')
  rows.append(dict(kind='baseline',trial=name,ap=np.mean([average_precision_score(y,s) for s in x]),auroc=np.mean([roc_auc_score(y,s) for s in x])))
 for batch in range(1,6):
  folder=results/f'pass_{batch}';receipt=json.loads((folder/'receipt.json').read_text());summary=pd.read_csv(folder/'summary.csv')
  expected=[s['trial'] for s in protocol['specifications'] if s['batch']==batch]
  if set(summary.trial)!=set(expected) or len(summary)!=30:raise ValueError('Incomplete pass')
  for row in summary.itertuples():
   scores=np.load(folder/(row.trial+'.npz'))['scores']
   if scores.shape!=(5,len(y)) or not np.isfinite(scores).all() or not ((scores>=0)&(scores<=1)).all():raise ValueError('Invalid OOF scores')
   ap=float(np.mean([average_precision_score(y,s) for s in scores]));auc=float(np.mean([roc_auc_score(y,s) for s in scores]))
   if abs(ap-row.ap)>1e-12 or abs(auc-row.auroc)>1e-12:raise ValueError('Saved metric differs')
   folds=pd.read_csv(folder/(row.trial+'_folds.csv'))
   if len(folds)!=25 or len(folds[['repeat','fold']].drop_duplicates())!=25:raise ValueError('Incomplete folds')
   rows.append(dict(kind='challenger',trial=row.trial,ap=ap,auroc=auc))
  best=summary.sort_values(['ap','trial'],ascending=[False,False]).iloc[0]
  if best.trial!=receipt['best']['trial'] or receipt['trials_completed']!=30:raise ValueError('Selection receipt differs')
  gate=all(v['gate'] and v['adjusted_lower'] is not None and v['adjusted_lower']>0 and best.auroc>=v['baseline_auroc'] for v in receipt['comparisons'].values())
  if gate!=receipt['eligible_for_submission']:raise ValueError('Gate differs')
  if gate:
   package=folder/f'Team5_Pass{batch}_Submission.zip'
   if sha(package)!=receipt['package_sha256']:raise ValueError('Candidate changed')
  counts.append(dict(pass_number=batch,trials=30,fold_fits=750,best=best.trial,ap=float(best.ap),eligible=bool(gate)))
 protected = {name: expected for name, expected in
              json.loads((HERE/'protected_baseline.json').read_text()).items()
              if Path(name).name != '.DS_Store'}
 for name,expected in protected.items():
  verify_protected_file(ROOT, name, expected)
 pd.DataFrame(rows).to_csv(HERE/'recomputed_metrics.csv',index=False)
 result=dict(trials_recomputed=150,fold_fits_documented=3750,baselines_recomputed=len(baseline.files),metric_tolerance=1e-12,passes=counts,protected_files_unchanged=len(protected),no_models_fitted_by_verifier=True,conditional_intervals='Copied from VM receipts, not independently recomputed by this metric verifier',source_files={str(p.relative_to(evidence)):sha(p) for p in evidence.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
 (HERE/'verification_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='source_files'},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);verify(p.parse_args().evidence)
