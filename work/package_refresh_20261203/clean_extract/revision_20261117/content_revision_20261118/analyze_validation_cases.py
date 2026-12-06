"""Read frozen artifacts; analyze saved blind scores and labeled validation cases."""
from pathlib import Path
import importlib.util,json,hashlib
import pandas as pd,numpy as np,joblib

def run(project,out):
    """Read preserved blind scores and explain four labeled validation cases using fitted trees."""
    R=Path(project).resolve();V=R/'revision_20261117';O=Path(out).resolve()
    if O.exists():raise ValueError('Use a new output directory to preserve evidence')
    O.mkdir(parents=True)
    r=V/'capacity_release';s=importlib.util.spec_from_file_location('frozen',r/'snapshot_blind_workflow.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.load_release(r)
    b=pd.read_csv(V/'capacity_blind_submission/predictions.csv');a=b.model1_prediction.eq(1);z=b.model2_prediction.eq(1)
    summary={'rows':len(b),'pearson_score_correlation':b.model1_score.corr(b.model2_score),'decision_agreement':float((a==z).mean()),'logistic_alerts':int(a.sum()),'forest_alerts':int(z.sum()),'both_alert':int((a&z).sum()),'logistic_only':int((a&~z).sum()),'forest_only':int((~a&z).sum()),'neither_alert':int((~a&~z).sum()),'source':'Preserved capacity-revision predictions; no outcome labels used'}
    (O/'Blind_Behaviour_Verified.json').write_text(json.dumps(summary,indent=2)+'\n')
    b.assign(overlap_group=np.select([a&z,a&~z,~a&z],['both','logistic_only','forest_only'],default='neither')).to_csv(O/'Blind_Alert_Overlap.csv',index=False)
    p=joblib.load(r/'model2.joblib');d=pd.read_csv(R/'Account_CS_data/validation.csv');features=['accounts_receivable','asset_growth','roa','accruals'];ids=['OBS000266','OBS000581','OBS000632','OBS000023'];cases=d.set_index('observation_id').loc[ids].reset_index();x=p[:-1].transform(cases);names=p.named_steps['impute'].get_feature_names_out(features);forest=p.named_steps['model'];attrs=[]
    # Follow each already-fitted tree. Parent-to-child probability changes add
    # to its leaf probability; averaging reconstructs the forest score, not a cause.
    for i,row in enumerate(x):
     contrib=np.zeros(len(names));base=0.
     for est in forest.estimators_:
      t=est.tree_;node=0
      def prob(n):v=t.value[n][0];return float(v[1]/v.sum())
      base+=prob(0)
      while t.children_left[node]!=t.children_right[node]:
       f=t.feature[node];child=t.children_left[node] if row[f]<=t.threshold[node] else t.children_right[node];contrib[f]+=prob(child)-prob(node);node=child
     contrib/=len(forest.estimators_);base/=len(forest.estimators_);score=p.predict_proba(cases.iloc[[i]])[0,1]
     assert np.isclose(base+contrib.sum(),score,atol=1e-12)
     for n,c in zip(names,contrib):attrs.append({'observation_id':cases.iloc[i].observation_id,'processed_feature':n,'probability_path_contribution':float(c),'root_baseline':base,'score':score,'method':'Mean parent-to-child probability changes along fitted tree paths; not SHAP and not causal'})
    cases['forest_score']=p.predict_proba(cases)[:,1];cases['original_threshold']=.17;cases['forest_prediction']=(cases.forest_score>=.17).astype(int);cases['case_type']=[('TP' if y else 'FP') if p else ('FN' if y else 'TN') for y,p in zip(cases.AAER_related,cases.forest_prediction)];cases.to_csv(O/'Validation_Case_Evidence.csv',index=False);pd.DataFrame(attrs).to_csv(O/'Validation_Tree_Path_Attributions.csv',index=False)
    print(json.dumps(summary,indent=2));print(pd.DataFrame(attrs).pivot(index='observation_id',columns='processed_feature',values='probability_path_contribution').round(5).to_string())

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--project",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.project,a.out)
