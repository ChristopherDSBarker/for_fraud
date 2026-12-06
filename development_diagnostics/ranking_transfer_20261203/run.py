"""Finite ranking/temporal development experiment; never read blind files.

Primary: mean outer-fold AP of a nested selector versus matched P5_10 and
prob_bag. This avoids comparing arbitrary ranking score scales across folds.
Pooled reference-CDF AP is secondary. Temporal years are 2017/2018 only: no
2019 labels exist. Historical development adaptation is disclosed, not erased.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,hashlib,json,time,sys,platform,zipfile
from pathlib import Path
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score as AP,roc_auc_score as AUC
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
BASE=['accounts_receivable','asset_growth','roa','accruals'];SEVEN=BASE+['revenue','leverage','gross_margin_change']
RATIOS=['asset_growth','roa','accruals','leverage','gross_margin_change','inventory_to_sales','receivables_to_revenue','cfo_to_net_income','gross_margin','current_ratio','revenue_growth','inventory_growth','roa_change','leverage_change']
P5=dict(learning_rate=.03,max_iter=400,max_leaf_nodes=3,max_depth=2,min_samples_leaf=25,l2_regularization=.3,early_stopping=False,random_state=42)
HASHES={'train.csv':'75a6c92670ec336dc8509e81e670daebeebbe6d7d06c2ce9920a3843fd611441','validation.csv':'22be9aa3f61bb12642bb77d043e6d305141cc14588afdc62429d76c2d3b470b1'}
DEADLINE=0

def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check():
 if DEADLINE and time.monotonic()>DEADLINE:raise TimeoutError('Finite experiment budget exhausted; checkpoints retained')
def specs():
 s=[dict(name='P5_10',kind='hgb',mode='quantile',fields=SEVEN),dict(name='hgb_company_bag',kind='bag',mode='quantile',fields=SEVEN)]
 for objective,depths in [('binary',[2,3,4]),('map',[2,3,4]),('pairwise',[2,3])]:
  for depth in depths:s.append(dict(name=f'xgb_{objective}_d{depth}',kind='xgb',objective=objective,depth=depth,fields=RATIOS,mode='raw',query='global'))
 s.append(dict(name='xgb_map_peer_d2',kind='xgb',objective='map',depth=2,fields=RATIOS,mode='raw',query='peer'))
 for objective in ['binary','rank']:
  for leaves in [3,7,15]:s.append(dict(name=f'lgb_{objective}_l{leaves}',kind='lgb',objective=objective,leaves=leaves,fields=RATIOS,mode='raw',query='global'))
 s.extend([dict(name='lgb_rank_peer_l7',kind='lgb',objective='rank',leaves=7,fields=RATIOS,mode='raw',query='peer'),dict(name='xgb_recent_d3',kind='xgb',objective='binary',depth=3,fields=RATIOS,mode='raw',recent=True),dict(name='lgb_recent_l7',kind='lgb',objective='binary',leaves=7,fields=RATIOS,mode='raw',recent=True),dict(name='hgb_peer_delta',kind='hgb',fields=RATIOS,mode='peer')])
 return s

def recipes():
 r={x['name']:[x['name']] for x in specs() if x['name']!='hgb_company_bag'}
 r['prob_bag']=['P5_10','hgb_company_bag']
 r['blend_global_rank']=['P5_10','xgb_map_d2','lgb_rank_l7']
 r['blend_diverse']=['P5_10','xgb_binary_d3','lgb_binary_l7','hgb_company_bag']
 return r

def prepare(f,s):
 fields=s['fields'];x=f[fields].replace([np.inf,-np.inf],np.nan).to_numpy(float);industry=f.industry.fillna('__missing__').astype(str).to_numpy()
 tr=dict(fields=fields,mode=s['mode'],references=[np.sort(v[np.isfinite(v)]).tolist() for v in x.T],categories=sorted(set(industry)) if s['mode']!='quantile' else [],peer={})
 if s['mode']=='peer':
  for key in set(industry):
   mask=industry==key
   if mask.sum()>=15:tr['peer'][key]=[float(np.nanmedian(v)) if np.isfinite(v).any() else 0. for v in x[mask].T]
  tr['global_median']=[float(np.nanmedian(v)) if np.isfinite(v).any() else 0. for v in x.T]
 return tr

def transform(f,tr):
 x=f[tr['fields']].replace([np.inf,-np.inf],np.nan).to_numpy(float);missing=np.isnan(x);industry=f.industry.fillna('__missing__').astype(str).to_numpy()
 if tr['mode']=='quantile':
  for j,ref in enumerate(tr['references']):
   a=np.asarray(ref);good=~missing[:,j]
   if len(a):x[good,j]=(np.searchsorted(a,x[good,j],side='left')+np.searchsorted(a,x[good,j],side='right'))/(2*len(a))
 elif tr['mode']=='peer':
  med=np.array([tr['peer'].get(v,tr['global_median']) for v in industry]);x=np.concatenate([x,x-med],axis=1)
 # Native learners retain NaN; flags and fitting-only one-hot industry are appended.
 onehot=np.array([[float(k==v) for k in tr['categories']] for v in industry]).reshape(len(f),len(tr['categories']))
 return np.concatenate([x,missing.astype(float),onehot],axis=1)

def fit(f,y,g,s):
 check();tr=prepare(f,s);x=transform(f,tr);kind=s['kind'];weights=None
 if s.get('recent'):weights=np.exp(np.log(2)*(f.fiscal_year.to_numpy()-f.fiscal_year.max())/3)
 if kind in ['hgb','bag']:
  models=[]
  for seed in ([101,211,307,401,503] if kind=='bag' else [42]):
   if kind=='bag':
    rng=np.random.default_rng(seed);sample=rng.choice(np.unique(g),size=len(np.unique(g)),replace=True);indices=np.concatenate([np.flatnonzero(g==v) for v in sample]);sub=f.iloc[indices];t=prepare(sub,s);xx=transform(sub,t);yy=y[indices]
   else:t=tr;xx=x;yy=y
   m=HistGradientBoostingClassifier(**dict(P5,random_state=seed)).fit(xx,yy);models.append(dict(transform=t,model=m))
  return dict(kind='ensemble',models=models)
 if kind=='xgb':
  from xgboost import XGBClassifier,XGBRanker
  params=dict(n_estimators=220,max_depth=s['depth'],learning_rate=.04,min_child_weight=10,reg_lambda=5.,subsample=1.,colsample_bytree=1.,tree_method='hist',n_jobs=2,random_state=42)
  if s['objective']=='binary':m=XGBClassifier(objective='binary:logistic',**params).fit(x,y,sample_weight=weights);return dict(kind='classifier',model=m,transform=tr)
  q=np.zeros(len(f),dtype=int) if s['query']=='global' else pd.factorize(f.industry.fillna('__missing__').astype(str)+'|'+f.fiscal_year.astype(str),sort=True)[0];order=np.argsort(q,kind='stable');m=XGBRanker(objective='rank:'+s['objective'],lambdarank_num_pair_per_sample=8,**params).fit(x[order],y[order],qid=q[order]);return dict(kind='ranker',model=m,transform=tr)
 from lightgbm import LGBMClassifier,LGBMRanker
 params=dict(n_estimators=220,num_leaves=s['leaves'],max_depth=-1,learning_rate=.04,min_child_samples=25,reg_lambda=5.,verbosity=-1,n_jobs=2,random_state=42,deterministic=True,force_col_wise=True)
 if s['objective']=='binary':m=LGBMClassifier(**params).fit(x,y,sample_weight=weights);return dict(kind='classifier',model=m,transform=tr)
 q=np.zeros(len(f),dtype=int) if s['query']=='global' else pd.factorize(f.industry.fillna('__missing__').astype(str)+'|'+f.fiscal_year.astype(str),sort=True)[0];order=np.argsort(q,kind='stable');_,counts=np.unique(q[order],return_counts=True);m=LGBMRanker(objective='lambdarank',label_gain=[0,1],lambdarank_truncation_level=100,**params).fit(x[order],y[order],group=counts);return dict(kind='ranker',model=m,transform=tr)

def score(f,m):
 if m['kind']=='ensemble':return np.mean([v['model'].predict_proba(transform(f,v['transform']))[:,1] for v in m['models']],axis=0)
 x=transform(f,m['transform']);return m['model'].predict_proba(x)[:,1] if m['kind']=='classifier' else m['model'].predict(x)
def ecdf(x,ref):return (np.searchsorted(ref,x,side='left')+np.searchsorted(ref,x,side='right'))/(2*max(1,len(ref)))
def partition(frame,y,g,a,b,log,label,keep=False):
 check();assert not set(g[a])&set(g[b]);f=frame.iloc[a];test=frame.iloc[b];raw={};ranks={};models={}
 for s in specs():
  m=fit(f,y[a],g[a],s);pred=score(test,m);ref=np.sort(score(f,m));assert np.isfinite(pred).all();raw[s['name']]=pred;ranks[s['name']]=ecdf(pred,ref);models[s['name']]=m
 out={}
 for name,members in recipes().items():
  out[name]=raw[members[0]] if len(members)==1 else np.mean([raw[v] for v in members],axis=0) if name=='prob_bag' else np.mean([ranks[v] for v in members],axis=0)
 log.append(dict(label=label,fit_rows=len(a),test_rows=len(b),group_overlap=0,fit_ids=frame.observation_id.iloc[a].tolist(),test_ids=frame.observation_id.iloc[b].tolist(),fit_max_year=int(f.fiscal_year.max()),test_min_year=int(test.fiscal_year.min())))
 return (out,models) if keep else out

def cv(frame,y,g,seed,folds,log,label):
 results={k:[] for k in recipes()}
 for i,(a,b) in enumerate(StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(frame,y,g)):
  pred=partition(frame,y,g,a,b,log,f'{label}-{i}')
  for name in results:results[name].append(float(AP(y[b],pred[name])))
 return {k:float(np.mean(v)) for k,v in results.items()}

def bootstrap(y,g,scores,baseline,folds,draws=4000):
 rng=np.random.default_rng(7331);ug,inv=np.unique(g,return_inverse=True);d=[]
 for _ in range(draws):
  w=rng.multinomial(len(ug),np.full(len(ug),1/len(ug)))[inv];values=[]
  for rep,fold,b in folds:
   if np.sum(w[b]*y[b])==0:continue
   values.append(AP(y[b],scores[rep,b],sample_weight=w[b])-AP(y[b],baseline[rep,b],sample_weight=w[b]))
  d.append(float(np.mean(values)))
 return dict(draws=draws,lower_familywise=float(np.quantile(d,.025)),upper_975=float(np.quantile(d,.975)),scope='Paired whole-company bootstrap conditional on fixed outer scores, mean-fold AP. Two one-sided comparisons at alpha .025 each; historical adaptation/retraining uncertainty excluded.')

def main(data,out,seconds):
 global DEADLINE
 started=time.monotonic();DEADLINE=started+seconds;out.mkdir(exist_ok=False,parents=True)
 for name,h in HASHES.items():assert sha(data/name)==h
 frame=pd.concat([pd.read_csv(data/n,dtype={'CIK':str,'observation_id':str}) for n in HASHES],ignore_index=True);y=frame.AAER_related.to_numpy();g=frame.CIK.to_numpy();assert len(frame)==1586 and y.sum()==400 and frame.observation_id.is_unique
 save(out/'protocol.json',dict(specs=specs(),recipes=recipes(),primary='Nested-selector mean outer-fold AP; comparisons to both matched references; no AUROC decline; no temporal mean-AP decline against either reference.',outer_seeds=[20261273,20261279],inner_folds=3,temporal_test_years=[2017,2018],future_labels_available=False,bootstrap_draws=4000,hidden_inputs_read=False,historical_development_inspection=True,source_hashes=HASHES,seconds=seconds))
 names=list(recipes());z={k:np.full((2,len(frame)),np.nan) for k in names+['nested_selector']};log=[];chosen=[];folds=[]
 for rep,seed in enumerate([20261273,20261279]):
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(frame,y,g),1):
   inner=cv(frame.iloc[a].reset_index(drop=True),y[a],g[a],seed+fold,3,log,f'inner-{rep}-{fold}');best=min(inner,key=lambda k:(-inner[k],k));pred=partition(frame,y,g,a,b,log,f'outer-{rep}-{fold}')
   for k in names:z[k][rep,b]=pred[k]
   z['nested_selector'][rep,b]=pred[best];folds.append((rep,fold,b));chosen.append(dict(repeat=rep,fold=fold,selected=best,inner=inner,test_indices=b.tolist()))
   save(out/'nested_selection.json',chosen);save(out/'fold_audit.json',log);np.savez_compressed(out/'outer_scores.npz',**z);print('OUTER',rep+1,fold,best,flush=True)
 temporal=[]
 for year in [2017,2018]:
  b=np.flatnonzero(frame.fiscal_year.eq(year).to_numpy());a=np.flatnonzero((frame.fiscal_year.lt(year)&~frame.CIK.isin(set(g[b]))).to_numpy());assert frame.fiscal_year.iloc[a].max()<year
  inner=cv(frame.iloc[a].reset_index(drop=True),y[a],g[a],year+177,3,log,f'time-inner-{year}');best=min(inner,key=lambda k:(-inner[k],k));pred=partition(frame,y,g,a,b,log,f'time-outer-{year}');np.savez_compressed(out/f'temporal_{year}.npz',indices=b,**pred,nested_selector=pred[best]);temporal.append(dict(year=year,selected=best,fit_rows=len(a),test_rows=len(b),metrics={k:dict(ap=float(AP(y[b],v)),auroc=float(AUC(y[b],v))) for k,v in dict(pred,nested_selector=pred[best]).items()}));print('TEMPORAL',year,best,flush=True)
 save(out/'temporal.json',temporal);save(out/'fold_audit.json',log)
 rows=[]
 for k in z:
  rows.append(dict(recipe=k,mean_outer_fold_ap=float(np.mean([AP(y[b],z[k][rep,b]) for rep,fold,b in folds])),mean_outer_fold_auroc=float(np.mean([AUC(y[b],z[k][rep,b]) for rep,fold,b in folds])),secondary_mean_pooled_ap=float(np.mean([AP(y,v) for v in z[k]])),mean_temporal_ap=float(np.mean([t['metrics'][k]['ap'] for t in temporal]))))
 summary=pd.DataFrame(rows).sort_values('mean_outer_fold_ap',ascending=False);summary.to_csv(out/'summary.csv',index=False);s=summary.set_index('recipe');interval={ref:bootstrap(y,g,z['nested_selector'],z[ref],folds) for ref in ['P5_10','prob_bag']}
 gate=all(interval[ref]['lower_familywise']>0 and s.loc['nested_selector','mean_outer_fold_auroc']>=s.loc[ref,'mean_outer_fold_auroc'] and s.loc['nested_selector','mean_temporal_ap']>=s.loc[ref,'mean_temporal_ap'] for ref in interval)
 full=cv(frame,y,g,20261291,5,log,'final-selection');best=min(full,key=lambda k:(-full[k],k));save(out/'full_selection.json',full)
 # Fit the single internally chosen recipe and both references for local reuse.
 needed=set(recipes()[best]+recipes()['P5_10']+recipes()['prob_bag']);models={}
 for spec in specs():
  if spec['name'] in needed:
   m=fit(frame,y,g,spec);models[spec['name']]=dict(model=m,reference=np.sort(score(frame,m)))
 bundle=dict(selected_recipe=best,recipes={k:recipes()[k] for k in set([best,'P5_10','prob_bag'])},models=models);joblib.dump(bundle,out/'exploratory_models.joblib',compress=3)
 frame[['observation_id','CIK','fiscal_year','AAER_related']].to_csv(out/'population.csv',index=False)
 import xgboost,lightgbm
 save(out/'environment.json',dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,xgboost=xgboost.__version__,lightgbm=lightgbm.__version__))
 save(out/'fold_audit.json',log);save(out/'result.json',dict(completed=True,selected_final_recipe=best,gate_passed=bool(gate),paired_intervals=interval,elapsed_seconds=time.monotonic()-started,primary_selector_ap=float(s.loc['nested_selector','mean_outer_fold_ap']),baseline_ap={ref:float(s.loc[ref,'mean_outer_fold_ap']) for ref in interval},scope='Development experiment only; no blind/public scores, no performance ceiling estimated or guaranteed; exported models are exploratory and not official competition adapters.'))
 print('COMPLETED',best,gate,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=1500);a=p.parse_args()
 with threadpool_limits(2):main(a.data,a.out,a.seconds)
