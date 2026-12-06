"""Synthetic checks only: no project fit, blind input or fabricated result."""
import unittest,numpy as np,pandas as pd
import run
class TransformTests(unittest.TestCase):
 def setUp(self):
  self.f=pd.DataFrame({c:[1.,np.nan,3.,4.] for c in run.RATIOS+run.SEVEN});self.f['industry']=['A','B','A','B'];self.f['fiscal_year']=[2016,2017,2018,2018]
 def test_frozen_spec_representation_has_no_new_industry_feature(self):
  s=run.specs()[0];t=run.prepare(self.f,s);self.assertEqual(t['categories'],[]);x=run.transform(self.f,t);self.assertEqual(x.shape,(4,14));self.assertTrue(np.isnan(x[1,:7]).all())
 def test_heldout_batch_and_new_category_cannot_mutate_fit_references(self):
  s=run.specs()[2];t=run.prepare(self.f,s);before=repr(t);row=self.f.iloc[:1].assign(industry='NEW',AAER_related=1,CIK='fake',fiscal_year=2021)
  a=run.transform(row,t);b=run.transform(pd.concat([row,self.f]),t)[0];np.testing.assert_array_equal(a[0],b);self.assertEqual(before,repr(t))
 def test_target_and_identifier_cannot_change_numeric_features(self):
  s=run.specs()[2];t=run.prepare(self.f,s);a=run.transform(self.f,t);b=run.transform(self.f.assign(AAER_related=[1,0,1,0],CIK=['z']*4,observation_id=['x']*4),t);np.testing.assert_array_equal(a,b)
if __name__=='__main__':unittest.main()
