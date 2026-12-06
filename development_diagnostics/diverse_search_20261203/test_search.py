"""Synthetic leakage and portable-scoring checks; never project evidence."""
import copy,unittest
from unittest.mock import patch
import numpy as np
import run as research
import predict
class SearchTests(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(5);self.rows=[]
  for i in range(100):
   row={f:float(rng.normal()) for f in research.EXPANDED};row.update(observation_id=str(i),industry=str(i%2),fiscal_year=str(2010+i%2))
   if i%4==0:row['roa']=None
   self.rows.append(row)
  self.y=np.array([i%2 for i in range(100)]);self.groups=np.array([str(i//2) for i in range(100)])
 def tiny(self):
  return dict(research.specs()[0],fields=research.BASE,params=dict(research.P5,max_iter=8,min_samples_leaf=4))
 def test_score_batch_and_label_invariance_for_rank_blend(self):
  s=self.tiny();arm,_=research.fit_arm(self.rows[:80],self.y[:80],self.groups[:80],s)
  reference=np.sort(predict.arm_scores(self.rows[:80],arm)).tolist()
  model=dict(schema='cs330_diverse_bundle_v1',aggregation='fixed_reference_rank',components=[dict(arm=arm,reference=reference,weight=1.)])
  scored=predict.probabilities(self.rows[80:],model)
  np.testing.assert_array_equal(predict.probabilities(self.rows[80:81],model),scored[:1])
  poisoned=[dict(row,AAER_related=999,CIK='fake',ticker='fake',company_name='fake') for row in self.rows[80:]]
  np.testing.assert_array_equal(predict.probabilities(poisoned[::-1],model)[::-1],scored)
 def test_peer_year_references_do_not_fit_on_scored_rows(self):
  tr=research.fit_transform(self.rows[:80],dict(self.tiny(),mode='peer_year'));before=copy.deepcopy(tr)
  a=predict.transform(self.rows[80:],tr)
  more=self.rows[80:]+[dict(self.rows[80],roa=-1e20)]
  np.testing.assert_allclose(predict.transform(more,tr)[:20],a,equal_nan=True)
  self.assertEqual(tr,before)
 def test_heldout_labels_cannot_change_fitted_partition_predictions(self):
  s=self.tiny();recipe=dict(name='P5_10',members=['P5_10'],aggregation='probability_average');a=np.arange(80);b=np.arange(80,100)
  with patch.object(research,'specs',return_value=[s]),patch.object(research,'recipes',return_value=[recipe]):
   original,_=research.partition(self.rows,self.y,self.groups,a,b)
   poisoned=self.y.copy();poisoned[b]=1-poisoned[b]
   changed,_=research.partition(self.rows,poisoned,self.groups,a,b)
   np.testing.assert_array_equal(original['P5_10'],changed['P5_10'])
   with self.assertRaises(AssertionError):research.partition(self.rows,self.y,self.groups,np.arange(81),b)
 def test_company_bootstrap_has_portable_parity(self):
  s=dict(self.tiny(),kind='bag',bootstrap_seeds=[101,211])
  arm,error=research.fit_arm(self.rows,self.y,self.groups,s)
  self.assertEqual(len(arm['members']),2);self.assertLessEqual(error,1e-12)
if __name__=='__main__':unittest.main()
