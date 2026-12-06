"""Synthetic label-adapter and integrity tests. No real reveal labels are used."""
from pathlib import Path
import json,tempfile,unittest,os,shutil
import numpy as np
import pandas as pd
import complete_reveal as c

class RevealTests(unittest.TestCase):
 def labels(self,root,ids,values,column='y'):
  path=root/'faculty.csv';pd.DataFrame({'observation_id':ids,column:values}).to_csv(path,index=False);return path
 def test_explicit_y_mapping_preserves_source(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);path=self.labels(root,['b','a'],[1,0]);before=c.sha(path)
   result=c.normalize_labels(path,['a','b'],label_column='y')
   self.assertEqual(list(result.columns),['observation_id','AAER_related']);self.assertEqual(result.AAER_related.tolist(),[1,0]);self.assertEqual(c.sha(path),before)
 def test_duplicate_id_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   path=self.labels(Path(d),['a','a'],[0,1])
   with self.assertRaisesRegex(ValueError,'unique'):c.normalize_labels(path,['a','b'],label_column='y')
 def test_partial_or_extra_ids_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   path=self.labels(Path(d),['a','c'],[0,1])
   with self.assertRaisesRegex(ValueError,'complete'):c.normalize_labels(path,['a','b'],label_column='y')
 def test_unknown_label_not_zero_filled(self):
  with tempfile.TemporaryDirectory() as d:
   path=self.labels(Path(d),['a','b'],[0,None])
   with self.assertRaisesRegex(ValueError,'Unknown'):c.normalize_labels(path,['a','b'],label_column='y')
 def test_missing_column_not_guessed(self):
  with tempfile.TemporaryDirectory() as d:
   path=self.labels(Path(d),['a','b'],[0,1])
   with self.assertRaisesRegex(ValueError,'actual faculty'):c.normalize_labels(path,['a','b'])
 def test_no_context_does_not_claim_missing_receivables(self):
  notes=c.descriptive_case_notes({'observation_id':'a'})
  self.assertEqual(notes[0],'financial context not supplied');self.assertNotIn('receivables missing',notes[0])
 def fixture(self,root):
  release=root/'release';submission=root/'submission';release.mkdir();submission.mkdir()
  (release/'model1.joblib').write_bytes(b'SYNTHETIC_NOT_A_MODEL')
  (release/'model2.joblib').write_bytes(b'SYNTHETIC_NOT_A_MODEL')
  lock={'state':'LOCKED_RETROSPECTIVE_SNAPSHOT','models':{'model1':{'threshold':.4},'model2':{'threshold':.6}},'file_hashes':{n:c.sha(release/n) for n in ['model1.joblib','model2.joblib']}}
  (release/'snapshot_lock.json').write_text(json.dumps(lock))
  pd.DataFrame({'observation_id':['a','b'],'model1_score':[.3,.7],'model1_prediction':[0,1],'model2_score':[.3,.7],'model2_prediction':[0,1]}).to_csv(submission/'predictions.csv',index=False)
  receipt={'rows':2,'snapshot_lock_sha256':c.sha(release/'snapshot_lock.json'),'predictions_sha256':c.sha(submission/'predictions.csv')}
  (submission/'prediction_receipt.json').write_text(json.dumps(receipt));return release,submission
 def test_changed_prediction_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);release,submission=self.fixture(root);c.verify_prediction_set(release,submission)
   with (submission/'predictions.csv').open('a') as f:f.write('modified\n')
   with self.assertRaisesRegex(ValueError,'predictions changed'):c.verify_prediction_set(release,submission)
 def test_changed_locked_file_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);release,submission=self.fixture(root);(release/'model1.joblib').write_bytes(b'changed')
   with self.assertRaisesRegex(ValueError,'Locked file changed'):c.verify_prediction_set(release,submission)
 def test_altered_decision_rejected_even_with_updated_csv_hash(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);release,submission=self.fixture(root);p=submission/'predictions.csv';frame=pd.read_csv(p);frame.loc[0,'model1_prediction']=1;frame.to_csv(p,index=False)
   receipt=json.loads((submission/'prediction_receipt.json').read_text());receipt['predictions_sha256']=c.sha(p);(submission/'prediction_receipt.json').write_text(json.dumps(receipt))
   with self.assertRaisesRegex(ValueError,'frozen cutoff'):c.verify_prediction_set(release,submission)


 def test_frozen_evaluator_end_to_end_with_synthetic_ids(self):
  project=os.environ.get('CS330_PROJECT_DIR')
  if not project:self.skipTest('Set CS330_PROJECT_DIR for an isolated frozen-evaluator integration test')
  source=Path(project)/'revision_20261117/capacity_release'
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);release=root/'release';shutil.copytree(source,release,ignore=shutil.ignore_patterns('__pycache__'))
   lock=json.loads((release/'snapshot_lock.json').read_text());submission=root/'submission';submission.mkdir()
   ids=['SYNTHETIC_ONLY_'+str(i) for i in range(12)]
   frame=pd.DataFrame({'observation_id':ids,'model1_score':np.linspace(.05,.95,12),'model2_score':np.linspace(.95,.05,12)})
   for model in ['model1','model2']:frame[model+'_prediction']=(frame[model+'_score']>=lock['models'][model]['threshold']).astype(int)
   frame.to_csv(submission/'predictions.csv',index=False)
   features=root/'synthetic_features.csv';pd.DataFrame({'observation_id':ids,'accounts_receivable':[1.]*12,'asset_growth':[.1]*12,'roa':[-.1]*12,'accruals':[.1]*12}).to_csv(features,index=False)
   receipt={'rows':12,'snapshot_lock_sha256':c.sha(release/'snapshot_lock.json'),'predictions_sha256':c.sha(submission/'predictions.csv'),'input_sha256':c.sha(features),'fixture':'SYNTHETIC ONLY'}
   (submission/'prediction_receipt.json').write_text(json.dumps(receipt))
   labels=root/'synthetic_labels.csv';pd.DataFrame({'faculty_id':ids,'y':[0,1]*6}).to_csv(labels,index=False)
   before={model:c.sha(release/(model+'.joblib')) for model in ['model1','model2']}
   proof=c.run(release,submission,labels,root/'evaluation',features,'faculty_id','y')
   self.assertEqual(proof['rows'],12);self.assertFalse(proof['model_refitted']);self.assertFalse(proof['cutoffs_changed'])
   self.assertFalse(proof['accounting_review_complete']);self.assertEqual(before,{model:c.sha(release/(model+'.joblib')) for model in before})
   self.assertEqual(len(pd.read_csv(root/'evaluation/blind_metrics.csv')),2)

if __name__=='__main__':unittest.main(verbosity=2)
