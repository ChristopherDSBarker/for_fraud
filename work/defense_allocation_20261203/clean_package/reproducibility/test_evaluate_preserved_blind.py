"""Synthetic outcome tests; none of these labels are project observations."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluate_preserved_blind import evaluate, evaluate_predictions, RELEASES, sha


class PreservedBlindEvaluationTests(unittest.TestCase):
    def setUp(self):
        # Scores cross the frozen 0.5 cutoff in all four confusion categories.
        self.predictions = pd.DataFrame({
            'observation_id': ['fixture1', 'fixture2', 'fixture3', 'fixture4'],
            'model1_score': [.9, .6, .4, .1], 'model1_prediction': [1, 1, 0, 0],
            'model2_score': [.8, .2, .7, .3], 'model2_prediction': [1, 0, 1, 0]})
        self.outcomes = pd.DataFrame({'observation_id': self.predictions.observation_id,
                                      'AAER_related': [1, 0, 1, 0]})
        self.thresholds = {'model1': .5, 'model2': .5}

    def test_shuffled_broader_release_preserves_fixed_population_and_counts(self):
        broader = pd.concat([self.outcomes.iloc[::-1], pd.DataFrame({
            'observation_id': ['unrelated_fixture'], 'AAER_related': [0]})])
        metrics, cases, extra = evaluate_predictions(self.predictions, broader, self.thresholds)
        self.assertEqual(extra, 1)
        first = metrics.set_index('model').loc['model1']
        self.assertEqual(first[['tn', 'fp', 'fn', 'tp']].tolist(), [1, 1, 1, 1])
        self.assertAlmostEqual(first.average_precision, 5 / 6)
        self.assertEqual(cases.model1_case_type.tolist(), ['TP', 'FP', 'FN', 'TN'])
        self.assertEqual(cases.models_disagree.tolist(), [False, True, True, False])

    def test_missing_duplicate_and_invalid_outcomes_are_rejected(self):
        for outcomes in [self.outcomes.iloc[:-1],
                         pd.concat([self.outcomes, self.outcomes.iloc[[0]]]),
                         self.outcomes.assign(AAER_related=[1, 0, np.nan, 0]),
                         self.outcomes.assign(AAER_related=[1, 0, 2, 0])]:
            with self.subTest(outcomes=outcomes.to_dict()), self.assertRaises(ValueError):
                evaluate_predictions(self.predictions, outcomes, self.thresholds)

    def test_changed_scores_and_binary_flags_are_rejected(self):
        for frame in [self.predictions.assign(model1_score=[np.nan, .6, .4, .1]),
                      self.predictions.assign(model1_score=[1.1, .6, .4, .1]),
                      self.predictions.assign(model1_prediction=[0, 1, 0, 0])]:
            with self.subTest(frame=frame.to_dict()), self.assertRaises(ValueError):
                evaluate_predictions(frame, self.outcomes, self.thresholds)

    def test_single_class_results_report_undefined_metrics_without_inventing_cases(self):
        outcomes = self.outcomes.assign(AAER_related=0)
        metrics, cases, _ = evaluate_predictions(self.predictions, outcomes, self.thresholds)
        self.assertTrue(metrics.auroc.isna().all())
        self.assertTrue(metrics.average_precision.isna().all())
        self.assertTrue(metrics.recall.isna().all())
        self.assertEqual(set(cases.model1_case_type), {'FP', 'TN'})

    def test_no_alert_precision_is_undefined(self):
        predictions = self.predictions.assign(model1_score=.1, model1_prediction=0)
        metrics, _, _ = evaluate_predictions(predictions, self.outcomes, self.thresholds)
        self.assertTrue(pd.isna(metrics.iloc[0].precision))
        self.assertEqual(metrics.iloc[0].recall, 0)

    def test_both_releases_write_traceable_results_without_loading_or_fitting_models(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            data = project / 'Account_CS_data'
            data.mkdir()
            features = data / 'blind_test_features.csv'
            self.predictions[['observation_id']].assign(accounts_receivable=[1, 2, 3, 4]).to_csv(features, index=False)
            for _, release_name, submission_name in RELEASES:
                release, submission = project / release_name, project / submission_name
                release.mkdir(parents=True); submission.mkdir(parents=True)
                model = release / 'model.joblib'
                model.write_bytes(b'Synthetic fixture, never unpickled')
                lock = {'features': ['accounts_receivable', 'asset_growth', 'roa', 'accruals'],
                        'file_hashes': {'model.joblib': sha(model)}, 'source_hashes': {},
                        'models': {m: {'threshold': .5} for m in self.thresholds}}
                lock_path = release / 'snapshot_lock.json'
                lock_path.write_text(json.dumps(lock))
                prediction_path = submission / 'predictions.csv'
                self.predictions.to_csv(prediction_path, index=False)
                (submission / 'prediction_receipt.json').write_text(json.dumps({
                    'rows': 4, 'input_sha256': sha(features),
                    'predictions_sha256': sha(prediction_path), 'snapshot_lock_sha256': sha(lock_path)}))
            labels, output = project / 'released.csv', project / 'results'
            self.outcomes.to_csv(labels, index=False)
            before = {str(p): sha(p) for p in project.rglob('*') if p.is_file()}
            with patch('joblib.load', side_effect=AssertionError('No model loading')):
                result = evaluate(project, labels, output)
            self.assertEqual(len(result), 4)
            cases = pd.read_csv(output / 'blind_case_review.csv')
            self.assertEqual(len(cases), 8)
            self.assertIn('accounts_receivable', cases)
            matrices = json.loads((output / 'confusion_matrices.json').read_text())
            self.assertEqual(matrices['original']['model1']['values'], [[1, 1], [1, 1]])
            self.assertEqual(matrices['capacity_revision']['model2']['values'], [[2, 0], [0, 2]])
            receipt = json.loads((output / 'evaluation_receipt.json').read_text())
            self.assertFalse(receipt['models_refitted'])
            self.assertEqual(receipt['evaluated_rows_per_release'], 4)
            for name, expected in receipt['output_sha256'].items():
                self.assertEqual(sha(output / name), expected)
            for name, expected in before.items():
                self.assertEqual(sha(name), expected)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                evaluate(project, labels, output)
            with self.assertRaisesRegex(ValueError, 'protected'):
                evaluate(project, labels, data / 'new_results')


if __name__ == '__main__':
    unittest.main()
