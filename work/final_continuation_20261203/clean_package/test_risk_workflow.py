import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import risk_workflow as w

class RiskWorkflowTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(7)
        self.X=pd.DataFrame(rng.normal(size=(60,4)),columns=w.FEATURES)
        self.y=np.array([0,1]*30)

    def test_name_selection_rejects_missing(self):
        with self.assertRaises(ValueError):w.NamedFeatures().transform(self.X.drop(columns=w.FEATURES[0]))

    def test_extra_outcome_and_reordered_columns_cannot_change_X(self):
        a=w.NamedFeatures().transform(self.X)
        b=w.NamedFeatures().transform(self.X.assign(AAER_related=self.y,future_event=self.y).iloc[:,::-1])
        pd.testing.assert_frame_equal(a,b)

    def test_numeric_strings_rejected(self):
        d=self.X.copy();d[w.FEATURES[0]]=d[w.FEATURES[0]].astype(str)
        with self.assertRaises(ValueError):w.NamedFeatures().transform(d)

    def test_duplicates_rejected(self):
        with self.assertRaises(ValueError):w.NamedFeatures().transform(pd.concat([self.X,self.X],axis=1))

    def test_infinite_values_become_missing_not_extreme_finite(self):
        d=self.X.copy();d.iloc[0,0]=np.inf
        self.assertTrue(np.isnan(w.NamedFeatures().transform(d).iloc[0,0]))

    def test_all_missing_fit_feature_rejected(self):
        d=self.X.copy();d.iloc[:,0]=np.nan
        with self.assertRaises(ValueError):w.TrainingWinsorizer().fit(d)

    def test_heldout_transform_cannot_change_training_statistics(self):
        pipe=w.build_pipeline('model1').fit(self.X,self.y)
        med=pipe.named_steps['impute'].statistics_.copy()
        low=pipe.named_steps['clip'].lower_.copy()
        high=pipe.named_steps['clip'].upper_.copy()
        mean=pipe.named_steps['scale'].mean_.copy()
        scores=pipe.predict_proba(self.X*1e10)[:,1]
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(med,pipe.named_steps['impute'].statistics_)
        np.testing.assert_array_equal(low,pipe.named_steps['clip'].lower_)
        np.testing.assert_array_equal(high,pipe.named_steps['clip'].upper_)
        np.testing.assert_array_equal(mean,pipe.named_steps['scale'].mean_)

    def test_serialized_pipeline_and_column_order(self):
        pipe=w.build_pipeline('model1').fit(self.X,self.y)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'pipeline.joblib';joblib.dump(pipe,path)
            loaded=joblib.load(path)
            np.testing.assert_allclose(pipe.predict_proba(self.X),loaded.predict_proba(self.X.iloc[:,::-1]))

    def test_group_folds_are_disjoint_cover_every_row_once(self):
        d=pd.DataFrame({'CIK':np.repeat(np.arange(50),2),'AAER_related':np.tile([0,1],50)})
        folds=w.materialize_folds(d)
        seen=[]
        for a,b in folds:
            self.assertFalse(set(d.iloc[a].CIK)&set(d.iloc[b].CIK));seen.extend(b)
        self.assertEqual(sorted(seen),list(range(len(d))))

    def test_exact_lag_skips_nonconsecutive_years_and_never_copies_Y(self):
        frame=pd.DataFrame({'CIK':['A','A','A','B'],'fiscal_year':[2010,2011,2013,2011],
                            'observation_id':['a0','a1','a3','b1'],'AAER_related':[0,1,0,1]})
        for i,c in enumerate(w.FEATURES):frame[c]=np.arange(4)+i*10
        result=w.exact_lag1(frame).set_index('observation_id')
        self.assertEqual(result.loc['a1','source_observation_id'],'a0')
        self.assertEqual(result.loc['a1','accounts_receivable'],0)
        self.assertEqual(result.loc['a1','AAER_related'],1)
        self.assertTrue(pd.isna(result.loc['a3','source_observation_id']))
        self.assertTrue(pd.isna(result.loc['b1','source_observation_id']))

    def test_metrics_counts_and_threshold_rule(self):
        y=np.array([0,0,1,1]);scores=np.array([.1,.7,.4,.9])
        m=w.metrics(y,scores,.5)
        self.assertEqual([m[x] for x in ['tn','fp','fn','tp']],[1,1,1,1])
        self.assertEqual(w.choose_threshold(y,scores),w.choose_threshold(y,scores))

    def test_freeze_requires_explicit_evidence_for_all_decisions(self):
        self.assertEqual(len(w.freeze_failures({})),8)
        fake={'feature_strategy':{'confirmed':True,'decision':'test','evidence_file':'missing.txt'}}
        self.assertTrue(any('evidence file missing' in x for x in w.freeze_failures(fake,Path('/tmp'))))

    def test_unconfirmed_override_retains_timing_check(self):
        # The override records administrative uncertainty; it cannot approve a timing design.
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dev=root/'artifacts/m5_development'; dev.mkdir(parents=True)
            (root/'release_approvals.json').write_text('{}')
            (dev/'development_manifest.json').write_text(json.dumps({'mode':'Retrospective as-supplied fixture'}))
            with patch.object(w,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'Unconfirmed local records'):
                    w.freeze()
                with self.assertWarns(RuntimeWarning):
                    with self.assertRaisesRegex(ValueError,'t-1 production design'):
                        w.freeze(allow_unapproved=True)
            self.assertFalse((root/'artifacts/frozen').exists())

    def test_no_blind_read_before_freeze(self):
        from unittest.mock import patch
        with patch.object(w,'frozen_manifest',side_effect=ValueError('No freeze')):
            with patch.object(w.pd,'read_csv',side_effect=AssertionError('Must not read blind data')):
                with self.assertRaisesRegex(ValueError,'No freeze'):
                    w.predict_blind('/does/not/exist.csv','/tmp/prediction.csv')

    def test_protected_output_rejected(self):
        with self.assertRaises(ValueError):w.assert_safe_output(w.ROOT/'read-only/new.csv')
        with self.assertRaises(ValueError):w.assert_safe_output(w.ROOT/'Account_CS_data/new.csv')

    def test_isolated_synthetic_freeze_predict_reveal_preserves_models(self):
        # No real blind data or actual approval evidence is used in this isolated test.
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'Account_CS_data';data.mkdir()
            dev=root/'artifacts/m5_development';dev.mkdir(parents=True)
            train=self.X.assign(observation_id=[f't{i}' for i in range(60)])
            val=self.X.head(2).assign(observation_id=['v1','v2'])
            train.to_csv(data/'train.csv',index=False);val.to_csv(data/'validation.csv',index=False)
            (data/'sec_filing_reference.csv').write_text('observation_id\n')
            (root/'risk_workflow.py').write_bytes((w.ROOT/'risk_workflow.py').read_bytes())
            (root/'requirements-continuation.txt').write_text('synthetic test only\n')
            (root/'synthetic_evidence.txt').write_text('Synthetic test fixture, not actual team approval.\n')
            keys=['feature_strategy','label_and_affected_year_rules','prediction_cutoff_and_horizon',
                  'source_versions_and_definitions','validation_interpretation','threshold_policy',
                  'research_and_extension_readings','team_authorization']
            approvals={k:dict(confirmed=True,decision='SYNTHETIC TEST ONLY',evidence_file='synthetic_evidence.txt') for k in keys}
            w.write_json(root/'release_approvals.json',approvals)
            models={}
            for kind in ['model1','model2']:
                model=w.build_pipeline(kind)
                if kind=='model2':model.set_params(model__n_estimators=3)
                model.fit(self.X,self.y);joblib.dump(model,dev/f'{kind}.joblib')
                models[kind]=dict(threshold=.5,model_sha256=w.sha(dev/f'{kind}.joblib'))
            w.write_json(dev/'development_manifest.json',dict(models=models,features=w.FEATURES,
                source_hashes={name:w.sha(data/name) for name in ['train.csv','validation.csv','sec_filing_reference.csv']}))
            blind=self.X.head(12).assign(observation_id=[f'b{i}' for i in range(12)],CIK=[str(i) for i in range(12)])
            blind.to_csv(root/'synthetic_blind.csv',index=False)
            pd.DataFrame({'observation_id':blind.observation_id,'AAER_related':self.y[:12]}).to_csv(root/'synthetic_labels.csv',index=False)
            with patch.object(w,'ROOT',root):
                w.freeze()
                w.predict_blind(root/'synthetic_blind.csv',root/'predictions.csv')
                before={k:w.sha(root/'artifacts/frozen'/f'{k}.joblib') for k in models}
                # A small bootstrap count keeps the lifecycle test fast.
                w.evaluate_reveal(root/'predictions.csv',root/'synthetic_labels.csv',bootstrap_replicates=20)
                after={k:w.sha(root/'artifacts/frozen'/f'{k}.joblib') for k in models}
                self.assertEqual(before,after)
                self.assertTrue((root/'artifacts/m6_reveal/metrics.csv').exists())
                with self.assertRaises(ValueError):
                    w.predict_blind(root/'synthetic_blind.csv',root/'predictions.csv')
                with self.assertRaises(ValueError):
                    w.evaluate_reveal(root/'predictions.csv',root/'synthetic_labels.csv',bootstrap_replicates=20)

if __name__=='__main__':unittest.main(verbosity=2)
