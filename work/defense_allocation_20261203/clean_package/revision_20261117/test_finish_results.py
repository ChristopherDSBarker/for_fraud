"""Isolated synthetic end-to-end checks; no actual blind labels or model fitting."""
import json,os,shutil,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
import complete_reveal as c
import finish_results as f

class ReportingTests(unittest.TestCase):
 def setUp(self):
  project=Path(os.environ['CS330_PROJECT_DIR']);self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
  self.release=self.root/'release';shutil.copytree(project/'revision_20261117/capacity_release',self.release,ignore=shutil.ignore_patterns('__pycache__'))
  self.sub=self.root/'submission';self.sub.mkdir();lock=json.loads((self.release/'snapshot_lock.json').read_text())
  ids=['SYNTHETIC_REPORT_'+str(i) for i in range(12)];scores=pd.DataFrame({'observation_id':ids,'model1_score':np.linspace(.05,.95,12),'model2_score':np.linspace(.95,.05,12)})
  for m in ['model1','model2']:scores[m+'_prediction']=(scores[m+'_score']>=lock['models'][m]['threshold']).astype(int)
  scores.to_csv(self.sub/'predictions.csv',index=False)
  (self.sub/'prediction_receipt.json').write_text(json.dumps({'rows':12,'snapshot_lock_sha256':c.sha(self.release/'snapshot_lock.json'),'predictions_sha256':c.sha(self.sub/'predictions.csv'),'input_sha256':'NOT_USED_SYNTHETIC_FIXTURE'}))
  self.labels=self.root/'synthetic_labels.csv';pd.DataFrame({'observation_id':ids,'AAER_related':[0,1]*6}).to_csv(self.labels,index=False)
  self.evaluation=self.root/'evaluation';c.run(self.release,self.sub,self.labels,self.evaluation)
 def test_end_to_end_comparison_and_matrix_orientation(self):
  before=c.sha(self.release/'model1.joblib');s=f.build(self.release,self.sub,self.evaluation,self.root/'report')
  self.assertEqual(sum(s[k] for k in ['both_correct','only_model1_correct','only_model2_correct','both_wrong']),12)
  matrices=json.loads((self.root/'report/confusion_matrices.json').read_text())
  self.assertEqual(matrices['model1']['column_order'],['predicted negative','predicted positive'])
  self.assertEqual(sum(map(sum,matrices['model1']['values'])),12)
  self.assertEqual(c.sha(self.release/'model1.joblib'),before)
  self.assertFalse(json.loads((self.root/'report/report_build_proof.json').read_text())['accounting_review_complete'])
 def test_tampered_metrics_rejected_before_output(self):
  path=self.evaluation/'blind_metrics.csv';d=pd.read_csv(path);d.loc[0,'tp']+=1;d.to_csv(path,index=False)
  with self.assertRaisesRegex(ValueError,'differs'):f.build(self.release,self.sub,self.evaluation,self.root/'report')
  self.assertFalse((self.root/'report').exists())
 def test_changed_normalized_labels_rejected(self):
  with (self.evaluation/'labels_normalized.csv').open('a') as stream:stream.write('forged,0\n')
  with self.assertRaisesRegex(ValueError,'provenance'):f.build(self.release,self.sub,self.evaluation,self.root/'report')
if __name__=='__main__':unittest.main()
