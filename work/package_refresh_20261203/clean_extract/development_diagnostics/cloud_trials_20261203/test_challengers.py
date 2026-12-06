"""Synthetic adapter/protocol checks. No project models or blind data."""
import copy,unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import run_challengers as r
import predict
class ChallengerTests(unittest.TestCase):
 def test_native_missing_paths_portable_parity_and_batch_independence(self):
  rng=np.random.default_rng(7);x=rng.normal(size=(160,4));x[rng.random(x.shape)<.3]=np.nan
  y=(np.nan_to_num(x[:,0])+np.isnan(x[:,1])>.2).astype(int)
  rows=[dict(zip(predict.BASE,v)) for v in x]
  s=dict(fields=predict.BASE,mode='raw',indicators=True);tr=r.fit_transform(rows,s)
  with threadpool_limits(1):
   m=HistGradientBoostingClassifier(max_iter=20,min_samples_leaf=5,early_stopping=False,random_state=42).fit(predict.transform(rows,tr),y)
   native=m.predict_proba(predict.transform(rows,tr))[:,1]
  exported=r.export(m,tr);portable=predict.probabilities(rows,exported)
  np.testing.assert_allclose(portable,native,rtol=0,atol=1e-12)
  np.testing.assert_allclose(predict.probabilities(rows[:1],exported),portable[:1],rtol=0,atol=1e-12)
  changed=[dict(v,AAER_related=1,CIK='fake',future_outcome=999) for v in rows]
  np.testing.assert_array_equal(portable,predict.probabilities(changed,exported))
 def test_peer_reference_does_not_fit_on_scored_rows(self):
  rows=[dict(industry='10',roa=float(i)) for i in range(30)]
  tr=r.fit_transform(rows,dict(fields=['roa'],mode='peer',indicators=True));before=copy.deepcopy(tr)
  test=[dict(industry='10',roa=15),dict(industry='new',roa=15),dict(industry='10',roa=None)]
  a=predict.transform(test,tr);b=predict.transform(test+[dict(industry='10',roa=-999)],tr)
  np.testing.assert_allclose(a,b[:3],equal_nan=True);self.assertEqual(tr,before)
  self.assertTrue(np.isnan(a[2,0]));self.assertEqual(a[2,1],1)
 def test_weighted_ap_ties_equal_sklearn(self):
  y=np.array([1,0,1,0,1]);s=np.array([.2,.2,.7,.4,.7]);weights=np.array([[1,1,1,1,1],[2,1,3,1,2]],float)
  np.testing.assert_allclose(r.weighted_ap(y,s,weights),[average_precision_score(y,s,sample_weight=w) for w in weights],rtol=0,atol=1e-12)
 def test_fixed_budget_and_no_extra_fields(self):
  specs=r.specs();self.assertEqual(len(specs),150);self.assertEqual(specs,r.specs())
  for b in range(1,6):self.assertEqual(sum(s['batch']==b for s in specs),30)
  for s in specs:self.assertFalse(set(s['fields'])&{'AAER_related','CIK','observation_id','company_name','ticker','fiscal_year'})
if __name__=='__main__':unittest.main()
