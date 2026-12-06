"""Synthetic invariants for the revision; never reads real blind outcomes."""
from pathlib import Path
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd
import business_models as b


class BusinessModelTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.X=pd.DataFrame(rng.uniform(1,10,size=(50,len(b.RAW))),columns=b.RAW)

    def test_formulas_and_invalid_denominator(self):
        x=self.X.copy();x.loc[0,'revenue']=0;x.loc[1,'total_assets']=-1
        f=b.BusinessFeatures().transform(x)
        self.assertTrue(pd.isna(f.loc[0,'receivables_to_revenue_rebuilt']))
        self.assertTrue(pd.isna(f.loc[1,'earnings_cash_gap_to_assets']))
        self.assertAlmostEqual(f.loc[2,'earnings_cash_gap_to_assets'],
            (x.loc[2,'net_income']-x.loc[2,'operating_cash_flow'])/x.loc[2,'total_assets'])

    def test_label_permutation_and_metadata_do_not_change_features(self):
        f=b.BusinessFeatures().transform(self.X)
        probe=self.X.assign(AAER_related=np.arange(50)%2,CIK='company',future_outcome=1)
        pd.testing.assert_frame_equal(f,b.BusinessFeatures().transform(probe.iloc[:,::-1]))

    def test_missing_source_field_rejected(self):
        with self.assertRaises(ValueError):b.BusinessFeatures().transform(self.X.drop(columns=['revenue']))

    def test_transform_does_not_refit_clipping(self):
        f=b.BusinessFeatures().transform(self.X);clip=b.TrainingClip().fit(f)
        low,high=clip.low_.copy(),clip.high_.copy();clip.transform(f*1e8)
        np.testing.assert_array_equal(low,clip.low_);np.testing.assert_array_equal(high,clip.high_)

    def test_serialization_has_stable_module_and_column_selection(self):
        model=b.pipeline('logistic').fit(self.X,np.arange(50)%2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.joblib';joblib.dump(model,path);loaded=joblib.load(path)
            np.testing.assert_allclose(loaded.predict_proba(self.X.iloc[:,::-1]),model.predict_proba(self.X))
            self.assertEqual(loaded.named_steps['construct'].__class__.__module__,'business_models')

    def test_capacity_output_cannot_modify_source_folders(self):
        import capacity_analysis
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaisesRegex(ValueError,'Protected'):
                capacity_analysis.run(root,root/'read-only/new')

    def test_release_output_cannot_modify_data_folder(self):
        import prepare_capacity_release
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaisesRegex(ValueError,'Protected'):
                prepare_capacity_release.prepare(root,root/'unused',root/'Account_CS_data/new')

    def test_group_folds_cover_rows_once(self):
        x=self.X.assign(CIK=np.repeat(np.arange(25),2),AAER_related=np.arange(50)%2)
        seen=[]
        for fit,hold in b.folds(x,5):
            self.assertFalse(set(x.iloc[fit].CIK)&set(x.iloc[hold].CIK));seen.extend(hold)
        self.assertEqual(sorted(seen),list(range(len(x))))


if __name__=='__main__':unittest.main(verbosity=2)
