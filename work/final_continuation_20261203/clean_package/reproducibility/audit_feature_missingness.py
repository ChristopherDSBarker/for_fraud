"""Read-only schema/missingness and frozen-forest adapter checks.

Blind feature values are inspected only for missing counts and schema. No blind
labels, scores or rankings enter training or model selection. Source CSVs and
sealed artifacts are never written. Missing history is not replaced with zero.
"""
import hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def audit(project=PROJECT):
 project=Path(project);sys.path.insert(0,str(project));from risk_workflow import FEATURES,exact_lag1
 frames={n:pd.read_csv(project/'Account_CS_data'/f'{n}.csv') for n in ['train','validation','blind_test_features','future_blind_test_features']}
 train=frames['train'];valid=frames['validation'];fields=[c for c in train.select_dtypes(include=[np.number]).columns if c not in ['AAER_related','CIK','fiscal_year']]
 profiles={};complete=[c for c in fields if train[c].notna().all() and valid[c].notna().all()]
 for name,frame in frames.items():
  if 'features' in name:assert 'AAER_related' not in frame
  profiles[name]={'rows':len(frame),'absent_financial_columns':sorted(set(fields)-set(frame)), 'missing_by_field':{c:int(pd.to_numeric(frame[c],errors='raise').replace([np.inf,-np.inf],np.nan).isna().sum()) for c in fields if c in frame}}
  assert not set(FEATURES)-set(frame)
 new_missing={n:[c for c in complete if c not in frames[n] or frames[n][c].isna().any()] for n in ['blind_test_features','future_blind_test_features']}
 # Missing exact prior years remain missing in the actual lag construction.
 fixture=pd.DataFrame(dict(CIK=['A','A','A'],fiscal_year=[2010,2011,2013],observation_id=['a','b','c'],AAER_related=[0,1,0]))
 for c in FEATURES:fixture[c]=[0.,2.,3.]
 lag=exact_lag1(fixture).set_index('observation_id');assert lag.loc['c',FEATURES].isna().all();assert (lag.loc['b',FEATURES]==0).all()
 # A genuine observed prior zero remains zero in a lag. Dividing by it is undefined.
 sys.path.insert(0,str(project/'revision_20261117'));from business_models import safe_ratio
 ratios=safe_ratio(pd.Series([2.,2.,np.nan,0.]),pd.Series([0.,np.nan,1.,2.]));assert ratios.iloc[:3].isna().all() and ratios.iloc[3]==0
 package=project/'competition_submission/Original_Forest_Submission.zip';receipt=json.loads((project/'competition_submission/Adapter_Verification.json').read_text());assert sha(package)==receipt['zip_sha256']
 with tempfile.TemporaryDirectory(prefix='cs330-frozen-forest-') as d:
  d=Path(d)
  with zipfile.ZipFile(package) as z:
   assert set(z.namelist())=={'model.json','predict.py','artifact_receipt.json'}
   for n,h in receipt['file_sha256'].items():assert hashlib.sha256(z.read(n)).hexdigest()==h
   z.extractall(d)
  subprocess.run([sys.executable,'-B',str(d/'predict.py'),'--input',str(project/'Account_CS_data/validation.csv'),'--model',str(d/'model.json'),'--output',str(d/'out.csv')],check=True,capture_output=True)
  scored=pd.read_csv(d/'out.csv').set_index('observation_id');expected=pd.read_csv(project/'artifacts/m5_development/validation_predictions.csv').set_index('observation_id')
  diff=float(np.max(np.abs(scored.loc[expected.index,'predicted_probability'].to_numpy()-expected.model2_score.to_numpy())));assert diff<=1e-12
 baseline=json.loads((project/'development_diagnostics/cloud_trials_20261203/protected_baseline.json').read_text());assert all(sha(project/n)==h for n,h in baseline.items())
 return {'source_sha256':{n:sha(project/'Account_CS_data'/f'{n}.csv') for n in frames},'profiles':profiles,'complete_in_train_and_validation':complete,'new_missing_or_absent_in_blind':new_missing,'missing_history_preserved':True,'zero_prior_denominator_returns_missing':True,'observed_zero_numerator_can_remain_zero':True,'raw_zero_filling_performed':False,'imputation_policy':'Frozen pair reuses training-fitted medians and four missing indicators. Missing raw values are not replaced with literal zero. HGB candidates preserve native missing values.','forest_package_sha256':sha(package),'adapter_validation_rows':len(valid),'adapter_max_abs_score_difference':diff,'protected_files_unchanged':len(baseline),'model_fitting_performed':False,'blind_labels_read':False,'blind_feature_scope':'Schema and missing-count audit only; no blind scoring or selection','submission_window':{'observed_date_pst':'2026-12-03','remaining':0,'used_last_24h':5,'next_slot_pst':'2026-12-04 10:18','upload_disabled':True},'scope':'Engineering and source-preservation evidence, not performance evidence or a course grade'}
if __name__=='__main__':print(json.dumps(audit(),indent=2))
