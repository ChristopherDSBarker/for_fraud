
"""Thirty fixed boosting specifications, training-only nested evaluation and portable parity.
Run beside a copy of the existing run_trials.py/predict.py/preprocessing.py:
python tune_C.py --data /path/to/train.csv --out /new/evidence --dry-run
python tune_C.py --data /path/to/train.csv --out /new/evidence
No validation, blind features, labels, network or leaderboard input is read.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,hashlib,json,platform,sys,time,zipfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_trials as old
import predict
SHA=old.SHA

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def specifications():
    # First row per block reproduces its saved winner; the other fourteen alter parameters only.
    variants=[(.02,400,2,7,40,3.),(.03,350,2,7,40,3.),(.05,200,2,7,40,3.),
              (.02,500,3,7,40,3.),(.03,350,3,7,40,3.),(.05,200,3,7,40,3.),
              (.03,300,2,7,60,10.),(.05,200,2,7,60,10.),(.03,300,3,7,60,10.),
              (.03,300,3,15,40,3.),(.05,200,3,15,40,10.),
              (.02,500,2,7,20,10.),(.03,300,2,15,30,10.),(.05,200,3,7,20,10.)]
    result=[]
    for block,baseline in [('revenue',(.05,150,3,7,40,1.)),('turnover_margin_missing',(.03,250,2,7,30,1.))]:
        for lr,it,depth,leaves,leaf,reg in [baseline]+variants:
            result.append({'trial':f'C{len(result)+1:02}', 'kind':'boost','block':block,
                           'params':dict(learning_rate=lr,max_iter=it,max_depth=depth,max_leaf_nodes=leaves,
                                         min_samples_leaf=leaf,l2_regularization=reg,early_stopping=False)})
    assert len(result)==30
    return result

def score_metrics(y,s):
    tn,fp,fn,tp=confusion_matrix(y,s>=.5,labels=[0,1]).ravel()
    return dict(ap=float(average_precision_score(y,s)),auroc=float(roc_auc_score(y,s)),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def folds_for(df,seed,n=5):
    folds=list(StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(df,df.AAER_related,df.CIK))
    for a,b in folds:
        assert not set(df.iloc[a].CIK)&set(df.iloc[b].CIK)
        assert df.iloc[a].AAER_related.nunique()==df.iloc[b].AAER_related.nunique()==2
    return folds

def fit_score(spec,x,y,a,b):
    pipe=old.build(spec)
    with threadpool_limits(limits=2):
        pipe.fit(x.iloc[a],y.iloc[a]);s=pipe.predict_proba(x.iloc[b])[:,1]
    return pipe,s

def select(rows):
    return sorted(rows,key=lambda r:(-r['mean_fold_ap'],len(old.BLOCKS[r['block']]),r['trial']))[0]['trial']

def main(data,out,dry):
    start=time.monotonic();data=Path(data);out=Path(out)
    if any(x in out.parts for x in ['read-only','Account_CS_data','snapshot_release_v2','capacity_release']):raise ValueError('Protected output')
    assert sha(data)==SHA,'Use the unchanged official training file'
    df=pd.read_csv(data,dtype={'observation_id':str,'CIK':str})
    assert len(df)==1309 and df.AAER_related.sum()==324 and df.observation_id.is_unique
    assert not df.duplicated(['CIK','fiscal_year']).any()
    specs=specifications();lookup={s['trial']:s for s in specs}
    out.mkdir(parents=True,exist_ok=True)
    protocol={'planned_configurations':30,'specifications':specs,'training_sha256':SHA,'training_rows':1309,
              'selection':'Highest mean of 5 company-separated fold APs, ties fewer fields then trial ID',
              'development_seed':42,'nested_outer_seed':20261201,'nested_outer_folds':5,'nested_inner_folds':3,
              'nested_inner_seeds':[101,102,103,104,105],
              'primary_metric':'average_precision_score','operating_cutoff':.5,
              'reference_trials':{'A22':'C01','B29':'C16'},'candidate_seed':42,
              'fields':{k:old.BLOCKS[k] for k in ['revenue','turnover_margin_missing']},
              'restriction':'No validation or blind reads; no public score used by code. Further training-only work after public exposure is disclosed; not a pristine independent study.',
              'public_score_guarantee':False,'frozen_project_models_changed':False,
              'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},
              'source_hashes':{str(p.name):sha(p) for p in [Path(__file__),HERE.parent/'run_trials.py',HERE.parent/'predict.py',HERE.parent/'preprocessing.py']}}
    if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==protocol
    else:write(out/'protocol.json',protocol)
    records=df.to_dict('records');y=df.AAER_related
    matrices={block:pd.DataFrame(predict.input_matrix(records,fields),columns=fields) for block,fields in protocol['fields'].items()}
    assert all('AAER_related' not in x.columns and 'CIK' not in x.columns for x in matrices.values())
    changed=dict(records[0],AAER_related=999,CIK='metadata',future_label=999)
    for fields in protocol['fields'].values():np.testing.assert_allclose(predict.input_matrix([records[0]],fields),predict.input_matrix([changed],fields),equal_nan=True)
    devfolds=folds_for(df,42)
    if dry:
        a,b=devfolds[0];x=matrices[specs[0]['block']];pipe,s=fit_score(specs[0],x,y,a,b)
        model=old.export(pipe,specs[0]);probe=predict.probabilities([records[i] for i in b],model)
        np.testing.assert_allclose(s,probe,rtol=0,atol=1e-10)
        print('DRY_PASS official hash, grouping, metadata isolation and export parity',flush=True);return
    if (out/'summary.csv').exists():raise FileExistsError('Preserve earlier run; choose a fresh evidence directory')
    fit_count=0;rows=[];foldrows=[];oofrows=[];parity=[]
    for spec in specs:
        x=matrices[spec['block']];aps=[];all_s=np.empty(len(df));elapsed=time.monotonic()
        for fold,(a,b) in enumerate(devfolds,1):
            pipe,s=fit_score(spec,x,y,a,b);fit_count+=1;all_s[b]=s;aps.append(average_precision_score(y.iloc[b],s))
            foldrows.append(dict(trial=spec['trial'],fold=fold,**score_metrics(y.iloc[b],s)))
            if fold==1:
                got=predict.probabilities([records[i] for i in b],old.export(pipe,spec))
                np.testing.assert_allclose(got,s,rtol=0,atol=1e-10)
                parity.append(dict(trial=spec['trial'],rows=len(b),max_abs_error=float(np.max(np.abs(got-s)))))
        idx=np.lexsort((df.observation_id.to_numpy(),-all_s))[:25]
        row=dict(trial=spec['trial'],block=spec['block'],mean_fold_ap=float(np.mean(aps)),fold_sd=float(np.std(aps,ddof=1)),
                 pooled_ap=float(average_precision_score(y,all_s)),precision_at_25=float(y.iloc[idx].mean()),seconds=time.monotonic()-elapsed)
        rows.append(row);oofrows.extend(dict(trial=spec['trial'],observation_id=i,AAER_related=int(a),score=float(b)) for i,a,b in zip(df.observation_id,y,all_s))
        pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);pd.DataFrame(foldrows).to_csv(out/'fold_metrics.csv',index=False)
        print('TRIAL',spec['trial'],'AP',round(row['mean_fold_ap'],6),'best_so_far',select(rows),flush=True)
    pd.DataFrame(oofrows).to_csv(out/'oof_predictions.csv',index=False)
    pd.DataFrame(parity).to_csv(out/'export_parity.csv',index=False)
    # Evaluate selection inside each outer fitting set, keeping outer companies unseen.
    nested=[];inner_rows=[];choices=[];split_rows=[]
    for outer,(a,b) in enumerate(folds_for(df,20261201),1):
        fitting=df.iloc[a].reset_index(drop=True);inner=folds_for(fitting,100+outer,3);rank=[]
        split_rows.extend(dict(outer_fold=outer,observation_id=df.iloc[i].observation_id,role='fit') for i in a)
        split_rows.extend(dict(outer_fold=outer,observation_id=df.iloc[i].observation_id,role='test') for i in b)
        for spec in specs:
            x=matrices[spec['block']].iloc[a].reset_index(drop=True);v=fitting.AAER_related;aps=[]
            for inner_fold,(ia,ib) in enumerate(inner,1):
                _,s=fit_score(spec,x,v,ia,ib);fit_count+=1;ap=float(average_precision_score(v.iloc[ib],s));aps.append(ap)
                inner_rows.append(dict(outer_fold=outer,trial=spec['trial'],inner_fold=inner_fold,ap=ap))
            rank.append(dict(trial=spec['trial'],block=spec['block'],mean_fold_ap=float(np.mean(aps))))
        winner=select(rank);choices.append(dict(outer_fold=outer,selected=winner))
        for arm,trial in [('fixed_A22','C01'),('fixed_B29','C16'),('nested_selection',winner)]:
            spec=lookup[trial];_,s=fit_score(spec,matrices[spec['block']],y,a,b);fit_count+=1
            nested.extend(dict(arm=arm,outer_fold=outer,observation_id=df.iloc[i].observation_id,CIK=df.iloc[i].CIK,AAER_related=int(y.iloc[i]),score=float(v)) for i,v in zip(b,s))
        print('NESTED',outer,'selected',winner,flush=True)
    pd.DataFrame(inner_rows).to_csv(out/'nested_inner.csv',index=False);pd.DataFrame(choices).to_csv(out/'nested_choices.csv',index=False)
    pd.DataFrame(split_rows).to_csv(out/'nested_splits.csv',index=False)
    nested=pd.DataFrame(nested);nested.to_csv(out/'nested_predictions.csv',index=False);summary=[]
    for arm,q in nested.groupby('arm'):
        aps=[average_precision_score(g.AAER_related,g.score) for _,g in q.groupby('outer_fold')]
        top=q.sort_values(['score','observation_id'],ascending=[False,True]).head(25)
        summary.append(dict(arm=arm,mean_outer_ap=float(np.mean(aps)),outer_sd=float(np.std(aps,ddof=1)),pooled_ap=float(average_precision_score(q.AAER_related,q.score)),precision_at_25=float(top.AAER_related.mean())))
    pd.DataFrame(summary).to_csv(out/'nested_summary.csv',index=False)
    # Conditional paired bootstrap over companies, with fixed OOF scores (not retraining uncertainty).
    pivot=nested.pivot(index=['observation_id','CIK','AAER_related'],columns='arm',values='score').reset_index()
    firms=pivot.CIK.unique();groups=[np.flatnonzero(pivot.CIK.to_numpy()==f) for f in firms];rng=np.random.default_rng(330);intervals=[]
    for other in ['fixed_A22','fixed_B29']:
        differences=[]
        for _ in range(1000):
            ix=np.concatenate([groups[j] for j in rng.integers(0,len(firms),len(firms))]);q=pivot.iloc[ix]
            if q.AAER_related.nunique()<2:continue
            differences.append(average_precision_score(q.AAER_related,q.nested_selection)-average_precision_score(q.AAER_related,q[other]))
        intervals.append(dict(comparison='nested_selection minus '+other,draws=len(differences),lower=float(np.quantile(differences,.025)),upper=float(np.quantile(differences,.975)),scope='conditional on fixed OOF scores; historical adaptation and retraining variation excluded'))
    pd.DataFrame(intervals).to_csv(out/'conditional_intervals.csv',index=False)
    best=select(rows);spec=lookup[best];pipe=old.build(spec)
    with threadpool_limits(limits=2):pipe.fit(matrices[spec['block']],y);native=pipe.predict_proba(matrices[spec['block']])[:,1]
    fit_count+=1;model=old.export(pipe,spec);model_path=out/'model.json';write(model_path,model)
    portable=predict.probabilities(records,model);np.testing.assert_allclose(native,portable,rtol=0,atol=1e-10)
    probes=df.head(30).drop(columns=['CIK','ticker','company_name','AAER_related']);probes.to_csv(out/'interface_probes.csv',index=False)
    predict.run(out/'interface_probes.csv',model_path,out/'interface_predictions.csv')
    archive=out/'Team5_C_Candidate.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:z.write(HERE.parent/'predict.py','predict.py');z.write(model_path,'model.json')
    receipt={'state':'COMPLETED','created_utc':datetime.now(timezone.utc).isoformat(),'configurations':30,'fits':fit_count,'seconds':time.monotonic()-start,
             'selected':best,'selected_specification':spec,'nested_summary':summary,'conditional_intervals':intervals,
             'training_sha256':SHA,'runtime':protocol['versions'],'full_train_export_max_error':float(np.max(np.abs(native-portable))),
             'candidate_zip_sha256':sha(archive),'submitted':False,'blind_or_validation_read':False,'frozen_models_changed':False,
             'clock_note':'VM wall clock is recorded verbatim; compare to client date separately, do not backdate.',
             'artifacts':{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='receipt.json'}}
    write(out/'receipt.json',receipt);print('COMPLETED',json.dumps(receipt),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args();main(a.data,a.out,a.dry_run)

