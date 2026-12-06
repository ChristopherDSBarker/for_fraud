"""Prepare an unchanged frozen-logistic competition adapter, without fitting.

This companion to the preserved forest adapter enables separate future aggregate
checks of both models. A competition evaluates one probability column per upload;
one forest result cannot establish blind metrics for the entire frozen pair.
"""
from pathlib import Path
import hashlib,importlib.util,json,sys,tempfile,zipfile,subprocess
import joblib,numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def export():
 sys.path.insert(0,str(PROJECT));release=PROJECT/'completion_m4_m7/snapshot_release_v2';lock=json.loads((release/'snapshot_lock.json').read_text());src=release/'model1.joblib'
 assert sha(src)==lock['models']['model1']['model_sha256'];pipe=joblib.load(src);s=pipe.named_steps;est=s['model'];assert list(est.classes_)==[0,1]
 model=dict(schema='frozen_logistic_parameters_v1',features=lock['features'],source_model_sha256=sha(src),source_lock_sha256=sha(release/'snapshot_lock.json'),preprocessing=dict(lower=s['clip'].lower_.tolist(),upper=s['clip'].upper_.tolist(),median=s['impute'].statistics_.tolist(),indicator_features=s['impute'].indicator_.features_.tolist(),mean=s['scale'].mean_.tolist(),scale=s['scale'].scale_.tolist()),coefficient=est.coef_[0].tolist(),intercept=float(est.intercept_[0]))
 # Reuse the checked CSV/schema/missing-value interface, replacing only the learner.
 code=(PROJECT/'reproducibility/competition_predict.py').read_text().replace('frozen_forest_parameters_v1','frozen_logistic_parameters_v1').replace('unchanged frozen forest','unchanged frozen logistic model').replace('tree parameters','logistic parameters').replace('export_competition.py','export_frozen_logistic.py')
 start=code.index("    # sklearn's tree prediction");end=code.index('\n\ndef run(',start)
 code=code[:start]+'''    linear = features @ np.asarray(model['coefficient']) + model['intercept']
    scores = np.empty(len(linear), dtype=float)
    positive = linear >= 0
    scores[positive] = 1 / (1 + np.exp(-linear[positive]))
    exp_value = np.exp(linear[~positive])
    scores[~positive] = exp_value / (1 + exp_value)
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError('Invalid predicted probabilities')
    return scores
'''+code[end:]
 data=pd.read_csv(PROJECT/'Account_CS_data/validation.csv');out=PROJECT/'competition_submission/Original_Logistic_Submission.zip';
 if out.exists():
  previous=json.loads((PROJECT/'competition_submission/Logistic_Adapter_Verification.json').read_text());assert sha(out)==previous['zip_sha256'],'Existing adapter changed; stop rather than overwrite'

 payload=(json.dumps(model,separators=(',',':'),allow_nan=False)+'\n').encode()
 with tempfile.TemporaryDirectory(prefix='cs330-logistic-') as temp:
  temp=Path(temp);(temp/'predict.py').write_text(code);(temp/'model.json').write_bytes(payload)
  spec=importlib.util.spec_from_file_location('portable_frozen_logistic',temp/'predict.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  native=pipe.predict_proba(data)[:,1];scores=module.probabilities(data.to_dict('records'),model);diff=float(np.max(np.abs(native-scores)));assert diff<=1e-12
  probes=pd.DataFrame([{n:v for n in model['features']} for v in [np.nan,np.inf,-np.inf,0.,1e30,-1e30]])
  probe_diff=float(np.max(np.abs(pipe.predict_proba(probes)[:,1]-module.probabilities(probes.to_dict('records'),model))));assert probe_diff<=1e-12
  subprocess.run([sys.executable,'-B',str(temp/'predict.py'),'--input',str(PROJECT/'Account_CS_data/validation.csv'),'--model',str(temp/'model.json'),'--output',str(temp/'scores.csv')],check=True,capture_output=True)
  actual=pd.read_csv(temp/'scores.csv');assert actual.observation_id.tolist()==data.observation_id.tolist();np.testing.assert_allclose(actual.predicted_probability,scores,rtol=0,atol=1e-12)
  with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('predict.py',code);z.writestr('model.json',payload)
 result=dict(role='Portable adapter of unchanged original frozen logistic model',source_model_sha256=sha(src),source_lock_sha256=sha(release/'snapshot_lock.json'),zip_sha256=sha(out),validation_rows=len(data),validation_max_abs_score_difference=diff,missing_extreme_probe_max_abs_difference=probe_diff,model_fitting_performed=False,blind_inputs_or_outcomes_opened=False,external_upload_performed=False,project_cutoff_unchanged=lock['models']['model1']['threshold'],competition_cutoff_note='Service secondary metrics use 0.5, distinct from the frozen project cutoff',file_sha256={'predict.py':hashlib.sha256(code.encode()).hexdigest(),'model.json':hashlib.sha256(payload).hexdigest()})
 (PROJECT/'competition_submission/Logistic_Adapter_Verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':export()
