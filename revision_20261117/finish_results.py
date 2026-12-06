"""Turn a verified reveal into report-ready tables and an editable slide outline.

No fitting or scoring takes place here. Run complete_reveal.py first, only after
actual course submission and genuine faculty outcome release. This module checks
saved counts against preserved decisions before writing a new results appendix.
It cannot certify label authenticity, submission or human Accounting review.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from complete_reveal import sha,verify_prediction_set


def build(release,submission,evaluation,out):
    """Verify saved predictions and reveal evidence, then write a new results appendix."""
    release,submission,evaluation,out=map(lambda x:Path(x).resolve(),[release,submission,evaluation,out])
    if out.exists():raise ValueError('Use a new results output directory')
    if any(p==out or p in out.parents for p in [release,submission,evaluation]):
        raise ValueError('Keep report outputs separate from preserved evidence')
    lock,receipt,predictions=verify_prediction_set(release,submission)
    proof=json.loads((evaluation/'evaluation_proof.json').read_text())
    if proof['snapshot_lock_sha256']!=sha(release/'snapshot_lock.json') or proof['predictions_sha256']!=sha(submission/'predictions.csv'):
        raise ValueError('Evaluation proof belongs to different predictions')
    labels=evaluation/'labels_normalized.csv'
    if sha(labels)!=proof['normalized_labels_sha256'] or proof['model_refitted'] or proof['cutoffs_changed']:
        raise ValueError('Evaluation labels or freeze provenance changed')
    y=pd.read_csv(labels,dtype={'observation_id':'string'})
    if y.observation_id.isna().any() or y.observation_id.duplicated().any() or set(y.observation_id)!=set(predictions.observation_id) or not y.AAER_related.isin([0,1]).all():
        raise ValueError('Evaluation label IDs or binary values invalid')
    frame=predictions.merge(y,on='observation_id',validate='one_to_one')
    if frame.AAER_related.nunique()!=2:raise ValueError('AUROC requires both observed classes')
    metrics=pd.read_csv(evaluation/'blind_metrics.csv').set_index('model')
    if metrics.index.has_duplicates or set(metrics.index)!=set(['model1','model2']):raise ValueError('Need exactly two model metric rows')
    lines=['# Blind results appendix','','Generated from the saved reveal and frozen predictions. Label provenance is recorded; actual submission, label authenticity and Accounting review are not certified by this script.','','| Model | Precision | Recall | F1 | AUROC | AP | TP | FP | FN | TN |','| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    matrices={};counts={}
    for model in ['model1','model2']:
        true=frame.AAER_related.to_numpy();pred=frame[model+'_prediction'].to_numpy();score=frame[model+'_score'].to_numpy()
        tp=int(((true==1)&(pred==1)).sum());fp=int(((true==0)&(pred==1)).sum());fn=int(((true==1)&(pred==0)).sum());tn=int(((true==0)&(pred==0)).sum())
        p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.;f=2*p*r/(p+r) if p+r else 0.
        expected=dict(tp=tp,fp=fp,fn=fn,tn=tn,n=len(frame),precision=p,recall=r,f1=f,auroc=roc_auc_score(true,score),average_precision=average_precision_score(true,score),threshold=lock['models'][model]['threshold'])
        if any(not np.isclose(float(metrics.loc[model,k]),v,rtol=1e-9,atol=1e-12) for k,v in expected.items()):raise ValueError('Saved metric differs from preserved evidence: '+model)
        counts[model]=expected;matrices[model]={'row_order':['actual negative','actual positive'],'column_order':['predicted negative','predicted positive'],'values':[[tn,fp],[fn,tp]]}
        lines.append('| '+ ' | '.join([model,*[f'{expected[k]:.4f}' for k in ['precision','recall','f1','auroc','average_precision']],*[str(expected[k]) for k in ['tp','fp','fn','tn']]])+' |')
    # Compare the same observations, rather than comparing different model subsets.
    disagreements=frame.loc[frame.model1_prediction.ne(frame.model2_prediction)].copy()
    summary={'rows':len(frame),'disagreement_rows':len(disagreements),'both_correct':int(((frame.model1_prediction==frame.AAER_related)&(frame.model2_prediction==frame.AAER_related)).sum()),'only_model1_correct':int(((frame.model1_prediction==frame.AAER_related)&(frame.model2_prediction!=frame.AAER_related)).sum()),'only_model2_correct':int(((frame.model2_prediction==frame.AAER_related)&(frame.model1_prediction!=frame.AAER_related)).sum()),'both_wrong':int(((frame.model1_prediction!=frame.AAER_related)&(frame.model2_prediction!=frame.AAER_related)).sum())}
    lines+=['','## Same-observation comparison',f"The two classifiers disagree on {len(disagreements)} of {len(frame)} observations. Only model 1 is correct on {summary['only_model1_correct']}; only model 2 is correct on {summary['only_model2_correct']}. This describes observed classification differences, not causes or a statistically established superiority claim.",'Precision measures positive-alert quality; recall measures coverage of supplied positives; F1 combines them. AUROC describes score ranking across thresholds. False positives consume review capacity; false negatives leave supplied positives unflagged. None establishes a fraud verdict.','## Case interpretation','Use representative_cases_for_accounting_review.csv from the reveal. Explain observed values, possible reporting-risk mechanisms, legitimate alternatives and the limits of the supplied outcome. A classification is established by the supplied outcome and frozen rule; an accounting cause is not. Report an absent case type as absent.','## Generalization','This is evaluation on the faculty blind sample. Enforcement selection, control sampling, uncertain source definitions and historical availability limit population and prospective claims. Do not tune models from these outcomes.']
    out.mkdir(parents=True)
    (out/'Blind_Results_Appendix.md').write_text('\n'.join(lines)+'\n')
    (out/'confusion_matrices.json').write_text(json.dumps(matrices,indent=2)+'\n')
    (out/'model_comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    disagreements.to_csv(out/'model_disagreements.csv',index=False)
    slide={'status':'Generated results content; merge into joint deck after actual case review','slides':[{'title':'Frozen blind performance','metrics':counts},{'title':'Where models differ','comparison':summary},{'title':'Representative errors','source':'representative_cases_for_accounting_review.csv','accounting_review_complete':False}]}
    (out/'Results_Slide_Content.json').write_text(json.dumps(slide,indent=2)+'\n')
    (out/'report_build_proof.json').write_text(json.dumps({'evaluation_proof_sha256':sha(evaluation/'evaluation_proof.json'),'metrics_sha256':sha(evaluation/'blind_metrics.csv'),'predictions_sha256':receipt['predictions_sha256'],'model_refitted':False,'accounting_review_complete':False,'submission_inferred':False},indent=2)+'\n')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['release','submission','evaluation','out']:p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(build(a.release,a.submission,a.evaluation,a.out),indent=2))
