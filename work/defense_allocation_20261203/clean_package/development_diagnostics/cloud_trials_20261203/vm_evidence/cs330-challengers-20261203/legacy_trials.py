"""Two predeclared, isolated 30-configuration batches. Only train.csv is used.
Best-of-search CV is development selection evidence, not independent test evidence.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,hashlib,json,platform,sys,time,zipfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import preprocessing as rw
import legacy_predict as predict
HERE=Path(__file__).resolve().parent
SHA='75a6c92670ec336dc8509e81e670daebeebbe6d7d06c2ce9920a3843fd611441'
B=predict.BASE
BLOCKS={'four':B,'revenue':B+['revenue'],'turnover':B+['turnover_new'],
 'turnover_receivables':B+['turnover_new','receivables_assets_new'],
 'turnover_cash':B+['turnover_new','cash_assets_new'],
 'turnover_margin':B+['turnover_new','margin_new'],
 'turnover_inventory_missing':B+['turnover_new','inventory_assets_new','missing_count_new'],
 'turnover_receivables_cash':B+['turnover_new','receivables_assets_new','cash_assets_new'],
 'turnover_margin_missing':B+['turnover_new','margin_new','missing_count_new']}
def specifications():
 a=[];b=[]
 for block in list(BLOCKS)[:6]:
  for depth,leaf in [(6,10),(4,20),(8,15)]:a.append(dict(kind='rf',block=block,params=dict(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,max_features='sqrt')))
 for block in ['four','revenue','turnover','turnover_receivables']:
  for depth,leaf in [(2,20),(3,40)]:a.append(dict(kind='boost',block=block,params=dict(max_iter=150,max_depth=depth,max_leaf_nodes=7,min_samples_leaf=leaf,learning_rate=.05,l2_regularization=1.,early_stopping=False)))
 for block in ['four','revenue','turnover','turnover_margin']:a.append(dict(kind='logistic',block=block,params=dict(C=.01,solver='liblinear',max_iter=3000)))
 for kind in ['rf','extra']:
  for block in list(BLOCKS)[6:]:
   for depth,leaf,weight in [(4,15,None),(6,10,None),(8,20,None),(6,10,'balanced')]:b.append(dict(kind=kind,block=block,params=dict(n_estimators=300,max_depth=depth,min_samples_leaf=leaf,max_features=.7,class_weight=weight)))
 for block in list(BLOCKS)[6:]:
  for depth,reg in [(2,1.),(3,10.)]:b.append(dict(kind='boost',block=block,params=dict(max_iter=250,max_depth=depth,max_leaf_nodes=7,min_samples_leaf=30,learning_rate=.03,l2_regularization=reg,early_stopping=False)))
 assert len(a)==len(b)==30
 return {'A':a,'B':b}
def build(spec):
 cls={'rf':RandomForestClassifier,'extra':ExtraTreesClassifier,'boost':HistGradientBoostingClassifier,'logistic':LogisticRegression}[spec['kind']]
 kw=dict(spec['params'],random_state=42)
 if spec['kind'] in ['rf','extra']:kw['n_jobs']=2
 return Pipeline([('clip',rw.TrainingWinsorizer()),('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler()),('model',cls(**kw))])
def export(pipe,spec):
 p=pipe.named_steps;e=p['model'];assert list(e.classes_)==[0,1]
 m={'schema':'cs330_cloud_parameters_v1','kind':spec['kind'],'features':BLOCKS[spec['block']],
 'preprocessing':{'lower':p['clip'].lower_.tolist(),'upper':p['clip'].upper_.tolist(),'median':p['impute'].statistics_.tolist(),'indicators':p['impute'].indicator_.features_.tolist(),'mean':p['scale'].mean_.tolist(),'scale':p['scale'].scale_.tolist()}}
 if spec['kind'] in ['rf','extra']:
  m['trees']=[]
  for est in e.estimators_:
   t=est.tree_;v=t.value[:,0,:];m['trees'].append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),leaf=(t.children_left==-1).tolist(),value=(v[:,1]/v.sum(axis=1)).tolist()))
 elif spec['kind']=='boost':
  m['intercept']=float(e._baseline_prediction[0,0]);m['trees']=[]
  for stage in e._predictors:
   t=stage[0].nodes;assert not t['is_categorical'].any()
   m['trees'].append(dict(left=t['left'].astype(int).tolist(),right=t['right'].astype(int).tolist(),feature=t['feature_idx'].astype(int).tolist(),threshold=t['num_threshold'].tolist(),leaf=t['is_leaf'].astype(bool).tolist(),value=t['value'].tolist()))
 else:m['coefficients']=e.coef_[0].tolist();m['intercept']=float(e.intercept_[0])
 return m

def main(data,out,batch,dry):
 out=Path(out).resolve()
 if any(c in out.parts for c in ['read-only','Account_CS_data','snapshot_release_v2','capacity_release','blind_submission','capacity_blind_submission']):raise ValueError('Protected output directory')
 out.mkdir(parents=True,exist_ok=True)
 assert hashlib.sha256(Path(data).read_bytes()).hexdigest()==SHA,'Official training file differs'
 df=pd.read_csv(data,dtype={'CIK':str,'observation_id':str});assert len(df)==1309 and int(df.AAER_related.sum())==324
 assert df.observation_id.is_unique and not df.duplicated(['CIK','fiscal_year']).any()
 specs=specifications();protocol=out/'protocol.json'
 body={'created_utc':datetime.now(timezone.utc).isoformat(),'batches':specs,'training_sha256':SHA,
  'selection':'Five shared StratifiedGroupKFold folds, shuffle seed 42; highest mean fold AP, ties fewer fields then trial ID',
  'boundaries':'Only train.csv; no validation or blind access; no dashboard feedback enters either batch; B predeclared before A submission',
  'scope':'Separate competition candidates; does not replace the handout frozen pair',
  'rationale':{'turnover':'Activity per assets','receivables/assets':'Credit exposure','cash/assets':'Liquidity','inventory/assets':'Stock intensity','margin':'Profitability pressure; product mix is an alternative','missing_count':'Data coverage, not fraud proof'},
  'formula_rules':'Finite numerator and strictly positive finite denominator; otherwise missing. Accruals and ROA retained as supplied, never divided again.',
  'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}}
 if not protocol.exists():protocol.write_text(json.dumps(body,indent=2)+'\n')
 else:assert json.loads(protocol.read_text())['batches']==specs
 records=df.to_dict('records');matrices={k:pd.DataFrame(predict.input_matrix(records,v),columns=v) for k,v in BLOCKS.items()}
 # Adversarial metadata cannot alter constructed model inputs.
 r0=records[0];r1=dict(r0,AAER_related=1-int(r0['AAER_related']),CIK='FORBIDDEN',future_label=999)
 for fields in BLOCKS.values():np.testing.assert_allclose(predict.input_matrix([r0],fields),predict.input_matrix([r1],fields),equal_nan=True)
 folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(df,df.AAER_related,df.CIK))
 for a,b in folds:assert not set(df.CIK.iloc[a])&set(df.CIK.iloc[b])
 if dry:
  # Exercise every model/export family without running the full search.
  for kind in ['rf','extra','boost','logistic']:
   spec=next(x for group in specs.values() for x in group if x['kind']==kind)
   x=matrices[spec['block']];pipe=build(spec)
   with threadpool_limits(limits=2):pipe.fit(x.iloc[folds[0][0]],df.AAER_related.iloc[folds[0][0]])
   m=export(pipe,spec);np.testing.assert_allclose(predict.probabilities(records[:20],m),pipe.predict_proba(x.iloc[:20])[:,1],rtol=0,atol=1e-10)
  print('DRY PASS: official-data hash, grouping, metadata exclusion and all four portable exports',flush=True);return
 folder=out/('batch_'+batch);folder.mkdir(exist_ok=True)
 if (folder/'summary.csv').exists():raise FileExistsError('Batch exists; preserve earlier evidence')
 summaries=[];fold_rows=[];prediction_rows=[]
 for j,spec in enumerate(specs[batch],1):
  trial=f'{batch}{j:02}';x=matrices[spec['block']];aps=[]
  for fold,(a,b) in enumerate(folds,1):
   pipe=build(spec)
   with threadpool_limits(limits=2):pipe.fit(x.iloc[a],df.AAER_related.iloc[a]);score=pipe.predict_proba(x.iloc[b])[:,1]
   ap=average_precision_score(df.AAER_related.iloc[b],score);aps.append(ap)
   tn,fp,fn,tp=confusion_matrix(df.AAER_related.iloc[b],score>=.5,labels=[0,1]).ravel()
   fold_rows.append(dict(trial=trial,fold=fold,ap=ap,auroc=roc_auc_score(df.AAER_related.iloc[b],score),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
   prediction_rows.extend(dict(trial=trial,fold=fold,observation_id=df.observation_id.iloc[i],AAER_related=int(df.AAER_related.iloc[i]),score=float(v)) for i,v in zip(b,score))
  q=pd.DataFrame(prediction_rows).query('trial==@trial').sort_values(['score','observation_id'],ascending=[False,True])
  summaries.append(dict(trial=trial,mean_fold_ap=float(np.mean(aps)),fold_ap_sd=float(np.std(aps,ddof=1)),pooled_oof_ap=average_precision_score(q.AAER_related,q.score),p25=q.head(25).AAER_related.mean(),fields=len(BLOCKS[spec['block']]),kind=spec['kind'],block=spec['block'],parameters=json.dumps(spec['params'],sort_keys=True)))
  pd.DataFrame(summaries).to_csv(folder/'summary.csv',index=False);pd.DataFrame(fold_rows).to_csv(folder/'fold_metrics.csv',index=False)
  print(trial,'AP',round(np.mean(aps),6),spec['kind'],spec['block'],flush=True)
 pd.DataFrame(prediction_rows).to_csv(folder/'oof_predictions.csv',index=False)
 best=sorted(summaries,key=lambda r:(-r['mean_fold_ap'],r['fields'],r['trial']))[0];spec=specs[batch][int(best['trial'][1:])-1];x=matrices[spec['block']]
 with threadpool_limits(limits=2):pipe=build(spec).fit(x,df.AAER_related)
 model=export(pipe,spec);scores=predict.probabilities(records,model)
 with threadpool_limits(limits=2):np.testing.assert_allclose(scores,pipe.predict_proba(x)[:,1],rtol=0,atol=1e-10)
 # Format dry test uses training-derived feature probes, never unseen blind data.
 probes=df.head(30).drop(columns=['CIK','ticker','company_name','AAER_related']).copy();inp=folder/'interface_probes.csv';probes.to_csv(inp,index=False)
 mp=folder/'model.json';mp.write_text(json.dumps(model,separators=(',',':'),allow_nan=False)+'\n')
 start=time.monotonic();assert predict.run(inp,mp,folder/'interface_predictions.csv')==30
 check=pd.read_csv(folder/'interface_predictions.csv');assert check.observation_id.is_unique and check.predicted_probability.between(0,1).all()
 zip_path=folder/('Team5_'+batch+'_Submission.zip')
 with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:z.write(HERE/'predict.py','predict.py');z.write(mp,'model.json')
 receipt={'batch':batch,'trials_completed':30,'fold_fits':150,'selected':best,'specification':spec,
  'selection_warning':'Best-of-30 development score; not nested independent evaluation',
  'trained_rows':len(df),'training_sha256':SHA,'runtime':body['versions'],'portable_parity_tolerance':1e-10,
  'interface_probe_rows':30,'interface_seconds':time.monotonic()-start,'zip_sha256':hashlib.sha256(zip_path.read_bytes()).hexdigest(),
  'created_utc':datetime.now(timezone.utc).isoformat(),'blind_features_or_labels_used':False,'frozen_project_models_changed':False}
 (folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('BATCH_COMPLETE',json.dumps(receipt),flush=True)
 with zipfile.ZipFile(folder/('batch_'+batch+'_evidence.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for f in folder.iterdir():
   if f.is_file() and f.suffix!='.zip':z.write(f,f.name)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--batch',choices=['A','B'],default='A');p.add_argument('--dry-run',action='store_true');a=p.parse_args();main(a.data,a.out,a.batch,a.dry_run)
