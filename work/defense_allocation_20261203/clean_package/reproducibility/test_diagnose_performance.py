"""Check dependence preservation and the saved diagnostic design, without refits."""
import json
import unittest
import numpy as np
import pandas as pd
import diagnose_performance as diagnosis


class DiagnosticDesignTests(unittest.TestCase):
    def test_block_shuffle_preserves_whole_equal_length_sequences(self):
        frame = pd.DataFrame({'CIK': ['a', 'a', 'b', 'b', 'c', 'c', 'd'],
                              'fiscal_year': [2011, 2010, 2010, 2011, 2014, 2013, 2012]})
        y = np.array([1, 0, 1, 1, 0, 0, 1])
        shuffled = diagnosis.shuffle_company_blocks(frame, y, np.random.default_rng(3))
        # Compare complete fiscal-year-ordered label sequences, not row marginals.
        def sequences(values):
            return sorted((len(group), tuple(values[group.sort_values('fiscal_year').index]))
                          for _, group in frame.groupby('CIK'))
        self.assertEqual(sequences(y), sequences(shuffled))
        np.testing.assert_array_equal(y, [1, 0, 1, 1, 0, 0, 1])

    def test_saved_run_has_declared_repeats_and_company_learning_design(self):
        folder = diagnosis.PROJECT / 'development_diagnostics/diagnosis_20261120'
        manifest = json.loads((folder / 'run_manifest.json').read_text())
        self.assertFalse(manifest['blind_data_or_outcomes_opened'])
        null = pd.read_csv(folder / 'shuffle_null.csv')
        self.assertEqual(null.groupby(['model', 'null_method']).size().tolist(), [20] * 4)
        self.assertTrue(null.pooled_training_oof_ap.between(0, 1).all())
        curve = pd.read_csv(folder / 'learning_curve.csv')
        self.assertEqual(len(curve), 50)
        for _, part in curve.groupby(['model', 'fold']):
            self.assertEqual(part.sort_values('fraction').fraction.tolist(), [.2, .4, .6, .8, 1.])
            self.assertTrue(part.sort_values('fraction').fit_rows.is_monotonic_increasing)
            self.assertEqual(part.heldout_base_rate.nunique(), 1)


if __name__ == '__main__':
    unittest.main()
