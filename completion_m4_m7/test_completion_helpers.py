"""Small synthetic checks for reusable helpers; no real blind labels or rows used.

Run from this package directory: python3 -m unittest -v test_completion_helpers
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import project_status
import snapshot_blind_workflow


class CompletionHelperTests(unittest.TestCase):
    def test_prediction_cannot_read_input_without_a_lock(self):
        with patch.object(snapshot_blind_workflow,'load_release',side_effect=ValueError('Missing lock')):
            with patch('pandas.read_csv',side_effect=AssertionError('Blind input must remain unread')):
                with self.assertRaisesRegex(ValueError,'Missing lock'):
                    snapshot_blind_workflow.predict('unused','missing','unread','unused')

    def test_status_detects_changed_prediction_and_does_not_claim_reveal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'risk_workflow.py').write_text('# synthetic project marker only\n')
            package=root/'completion_m4_m7'
            release=package/'snapshot_release_v2';release.mkdir(parents=True)
            (release/'model.txt').write_text('synthetic model bytes')
            lock={'state':'LOCKED_RETROSPECTIVE_SNAPSHOT','design':'synthetic fixture only',
                  'file_hashes':{'model.txt':project_status.digest(release/'model.txt')}}
            lock_path=release/'snapshot_lock.json';lock_path.write_text(json.dumps(lock))
            submission=package/'blind_submission';submission.mkdir()
            prediction=submission/'predictions.csv';prediction.write_text('synthetic only\n')
            receipt={'predictions_sha256':project_status.digest(prediction),
                     'snapshot_lock_sha256':project_status.digest(lock_path),'rows':1,
                     'created_utc':'SYNTHETIC','status':'SYNTHETIC_ONLY','company_id_available':False}
            (submission/'prediction_receipt.json').write_text(json.dumps(receipt))
            # Toy ledgers test location/schema precedence, not real rubric credit.
            canonical=root/'reproducibility/Handout_72_Criterion_Evidence.csv'
            canonical.parent.mkdir()
            canonical.write_text('criterion_id,course,requirement,status,limitations_or_remaining,evidence_scope\n'
                                 'fixture-A,CS,fixture criterion,EVIDENCED,scope limit,fixture only\n'
                                 'fixture-B,CS,fixture outcome,Awaiting genuine outcomes,fixture outcome absent,fixture only\n')
            (package/'handout_rubric_evidence.csv').write_text('CS_criterion,status,remaining\nold fixture,PARTIAL,old record\n')
            healthy=project_status.inspect_project(root)
            self.assertEqual(healthy['errors'],[])
            self.assertEqual(healthy['genuine_blind_performance'],'NOT_EVIDENCED')
            self.assertEqual(Path(healthy['rubric_source']),canonical.resolve())
            self.assertEqual(len(healthy['rubric_open_items']),1)
            self.assertEqual(healthy['rubric_open_items'][0]['remaining'],'fixture outcome absent')
            self.assertTrue(healthy['handoff_notes'])
            self.assertFalse(any('Submit' in item for item in healthy['remaining']))
            canonical.unlink()  # Delete only the disposable test fixture.
            legacy=project_status.inspect_project(root)
            self.assertEqual(Path(legacy['rubric_source']),(package/'handout_rubric_evidence.csv').resolve())
            self.assertEqual(legacy['rubric_open_items'][0]['CS_criterion'],'old fixture')
            prediction.write_text('changed synthetic evidence\n')
            changed=project_status.inspect_project(root)
            self.assertEqual(changed['status'],'EVIDENCE_ERROR')
            self.assertTrue(any('predictions' in error for error in changed['errors']))

    def test_wrong_project_path_is_explained(self):
        with tempfile.TemporaryDirectory() as directory:
            status=project_status.inspect_project(directory)
            self.assertEqual(status['status'],'INVALID_PROJECT_PATH')


if __name__=='__main__':
    unittest.main(verbosity=2)
