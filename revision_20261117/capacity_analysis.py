"""Additional development scenarios. Does not change any frozen prediction.

The 10% review budget is a declared scenario, not an instructor requirement.
Ranked worklists are separate from the existing frozen binary classifications.
"""
import argparse
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict
from threadpoolctl import threadpool_limits


def run(project,out):
    project,out=Path(project).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('Use a new output directory')
    if any(out==project/n or project/n in out.parents for n in ['read-only','Account_CS_data']):
        raise ValueError('Protected source folder')
    # Explicit module loading avoids another checkout cached on sys.path.
    import importlib.util
    spec=importlib.util.spec_from_file_location('risk_workflow',project/'risk_workflow.py')
    w=importlib.util.module_from_spec(spec);sys.modules['risk_workflow']=w;spec.loader.exec_module(w)
    train,validation=w.load_development()
    manifest=json.loads((project/'artifacts/m5_development/development_manifest.json').read_text())
    out.mkdir(parents=True);rows=[];queues=[]
    with threadpool_limits(limits=1):
        for name in ['model1','model2']:
            path=project/'artifacts/m5_development'/(name+'.joblib')
            if w.sha(path)!=manifest['models'][name]['model_sha256']:raise ValueError('Original model changed')
            model=joblib.load(path)
            # Hyperparameters are the existing training-selected ones. This OOF
            # sensitivity is explicitly not nested/unbiased model evaluation.
            oof=cross_val_predict(model,train,train[w.LABEL],cv=w.materialize_folds(train),method='predict_proba',n_jobs=1)[:,1]
            threshold=float(np.quantile(oof,.90))
            scores=model.predict_proba(validation)[:,1]
            rows.append(dict(model=name,policy='fixed training OOF 90th percentile',**w.metrics(validation[w.LABEL],scores,threshold),flagged=int((scores>=threshold).sum())))
            # Exact review capacity is a ranking task, separate from a fixed
            # probability threshold. Stable ID ties make the queue reproducible.
            queue=validation[['observation_id','CIK','fiscal_year',w.LABEL]].copy()
            queue['score']=scores;queue=queue.sort_values(['score','observation_id'],ascending=[False,True],kind='stable')
            queue['rank']=np.arange(1,len(queue)+1);k=int(np.ceil(.10*len(queue)))
            queue['in_top10pct_review_queue']=queue['rank'].le(k)
            selected=queue.in_top10pct_review_queue.to_numpy();y=queue[w.LABEL].to_numpy()
            tp=int(((y==1)&selected).sum());fp=int(((y==0)&selected).sum());fn=int(((y==1)&~selected).sum());tn=int(((y==0)&~selected).sum())
            rows.append(dict(model=name,policy='separate top10pct validation review queue',n=len(y),base_rate=float(y.mean()),
                precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),tn=tn,fp=fp,fn=fn,tp=tp,
                flagged=k,threshold=None,limitation='Ranking diagnostic; not a replacement for frozen probability-threshold predictions'))
            queue['model']=name;queues.append(queue)
    pd.DataFrame(rows).to_csv(out/'review_policy_comparison.csv',index=False)
    pd.concat(queues).to_csv(out/'validation_review_queues.csv',index=False)
    (out/'scope.json').write_text(json.dumps(dict(status='DEVELOPMENT_SCENARIOS_ONLY',review_budget=.10,
        blind_data_read=False,frozen_artifacts_changed=False,policy_approved_by_team=False,
        note='Budget is an explicit scenario. No new blind predictions or labels used.'),indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();run(args.project,args.out)
