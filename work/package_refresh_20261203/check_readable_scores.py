from pathlib import Path
import pandas as pd,numpy as np,json
root=Path('development_diagnostics/cloud_trials_20261203');results=root/'vm_evidence/cs330-challengers-20261203/results'
df=pd.read_csv(root/'all_oof_scores.csv.gz',float_precision='round_trip');train=pd.read_csv('Account_CS_data/train.csv');base=np.load(results/'baselines.npz');n=0
for (arm,repeat),frame in df.groupby(['arm','repeat'],sort=False):
 scores=base[arm][int(repeat)-1] if arm in base.files else np.load(results/f'pass_{arm[1]}'/(arm+'.npz'))['scores'][int(repeat)-1]
 if not np.array_equal(frame.score.to_numpy(),scores):raise ValueError('Readable score differs')
 for col in ['observation_id','CIK','AAER_related']:
  if not np.array_equal(frame[col].to_numpy(),train[col].to_numpy()):raise ValueError('Readable metadata differs')
 n+=1
assert len(df)==994840 and n==760
print(json.dumps({'rows':len(df),'arm_repeat_groups':n,'score_max_abs_difference':0.0,'training_metadata_matches':True}))
