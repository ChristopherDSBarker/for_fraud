from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, runpy, contextlib, tempfile
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
P=Path.home()/'cs330-project'
source=P/'train.csv'
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert sha(source)=='75a6c92670ec336dc8509e81e670daebeebbe6d7d06c2ce9920a3843fd611441', 'Unexpected training data'
R=Path(tempfile.mkdtemp(prefix='ap_comparison_',dir=P))
os.environ['LAB3_TRAIN']=str(source)
os.environ['LAB3_OUTPUT']=str(R/'lab_f1_run')
print('RUN',str(R),flush=True)
print('Existing lab workflow plus AP selection on training folds only; no blind data.',flush=True)
with (R/'training_log.txt').open('w') as log, contextlib.redirect_stdout(log):
 d=runpy.run_path(str(P/'train_lab3.py'))
 X,y,g=d['X_train'],d['y_train'],d['g_train']
 H,Y=d['X_holdout'],d['y_holdout']
 folds=list(d['cv'].split(X,y,g))
 assert all(not(set(g.iloc[a])&set(g.iloc[b])) for a,b in folds)
 assert not(set(g)&set(d['g_holdout']))
 ap=GridSearchCV(clone(d['pipeline']),d['grid'],scoring='average_precision',cv=folds,n_jobs=4,pre_dispatch=4,error_score='raise',refit=True)
 ap.fit(X,y)
 rows=[]
 scores=pd.DataFrame({'observation_id':d['raw'].iloc[d['b']]['observation_id'].to_numpy(),'AAER_related':Y.to_numpy()})
 models={'baseline':d['pipeline'],'F1_selected':d['search'].best_estimator_,'AP_selected':ap.best_estimator_}
 for name,model in models.items():
  margin=model.decision_function(H)
  native=model.predict(H)
  tn,fp,fn,tp=confusion_matrix(Y,native,labels=[0,1]).ravel()
  rows.append({'model':name,'policy':'native margin 0','AP':float(average_precision_score(Y,margin)),'AUROC':float(roc_auc_score(Y,margin)),'precision':float(precision_score(Y,native,zero_division=0)),'recall':float(recall_score(Y,native,zero_division=0)),'F1':float(f1_score(Y,native,zero_division=0)),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)})
  calibrated=CalibratedClassifierCV(estimator=clone(model),method='sigmoid',cv=folds,n_jobs=4)
  calibrated.fit(X,y)
  prob=calibrated.predict_proba(H)[:,1]
  flag=prob>=.5
  tn,fp,fn,tp=confusion_matrix(Y,flag,labels=[0,1]).ravel()
  rows.append({'model':name,'policy':'sigmoid probability 0.5','AP':float(average_precision_score(Y,prob)),'AUROC':float(roc_auc_score(Y,prob)),'precision':float(precision_score(Y,flag,zero_division=0)),'recall':float(recall_score(Y,flag,zero_division=0)),'F1':float(f1_score(Y,flag,zero_division=0)),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)})
  scores[name+'_margin']=margin
  scores[name+'_probability']=prob
  joblib.dump(calibrated,R/(name+'_sigmoid.joblib'))
 pd.DataFrame(rows).to_csv(R/'comparison_metrics.csv',index=False)
 scores.to_csv(R/'holdout_scores.csv',index=False)
 pd.DataFrame(ap.cv_results_).to_csv(R/'ap_cv_results.csv',index=False)
 proof={'created_utc':datetime.now(timezone.utc).isoformat(),'training_sha256':sha(source),'original_script_sha256':sha(P/'train_lab3.py'),'experiment_script_sha256':sha('/tmp/cs330_compare_ap.py'),'holdout':d['holdout_split'],'features':d['FEATURES'],'F1_best_params':d['search'].best_params_,'AP_best_params':ap.best_params_,'F1_best_CV':float(d['search'].best_score_),'AP_best_CV':float(ap.best_score_),'no_blind_data_read':True,'frozen_project_models_changed':False,'holdout_history':'Previously used development holdout; not new independent confirmation','calibration':'sigmoid on three company-disjoint fitting folds'}
 (R/'experiment_proof.json').write_text(json.dumps(proof,indent=2))
 (R/'comparison_run.py').write_bytes(Path('/tmp/cs330_compare_ap.py').read_bytes())
print('HOLDOUT',json.dumps(proof['holdout']),flush=True)
print('F1_PARAMS',json.dumps(proof['F1_best_params']),'CV_F1',proof['F1_best_CV'],flush=True)
print('AP_PARAMS',json.dumps(proof['AP_best_params']),'CV_AP',proof['AP_best_CV'],flush=True)
print(pd.DataFrame(rows).round(6).to_string(index=False),flush=True)
print('COMPLETED',str(R),flush=True)
