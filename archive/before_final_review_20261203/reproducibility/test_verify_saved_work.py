"""Use temporary copies to prove that damaged evidence is rejected.

These are deliberately fake fixtures. They never become project results.
"""
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from xml.sax.saxutils import escape
import pandas as pd
import verify_saved_work as audit


class PreservedEvidenceTests(unittest.TestCase):
    def test_public_receipt_rejects_a_changed_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidate = root / 'development_diagnostics/cloud_trials_20261201'
            (candidate / 'evidence/batch_A').mkdir(parents=True)
            model = candidate / 'evidence/batch_A/model.json'
            source = candidate / 'predict.py'
            model.write_text('{}'); source.write_text('# fixture only')
            receipt = {'status': 'Completed', 'exit_code': 0,
                       'local_model_sha256': audit.sha(model),
                       'model_sha256_display_prefix': audit.sha(model)[:16],
                       'local_predict_sha256': audit.sha(source),
                       'predict_sha256_display_prefix': audit.sha(source)[:16],
                       'public_metrics': {'average_precision': 0.25},
                       'submission_id': 'fixture', 'public_scored_rows': 2,
                       'input_rows_processed': 4, 'threshold': 0.5}
            (candidate / 'evidence/team5_evaluation_receipt.json').write_text(json.dumps(receipt))
            self.assertEqual(audit.verify_competition_record(root)['candidate'],
                             'A22; separate from the two preserved project classifiers')
            # A later public receipt must be checked too, rather than silently
            # reporting only A22 and missing corruption of the B29 export.
            (candidate / 'evidence/batch_B').mkdir()
            later_model = candidate / 'evidence/batch_B/model.json'
            later_model.write_text('{"fixture": "later"}')
            later = dict(receipt, submission_id='later-fixture',
                         local_model_sha256=audit.sha(later_model),
                         model_sha256_display_prefix=audit.sha(later_model)[:16])
            receipt['batch_B_public_evaluation'] = later
            (candidate / 'evidence/team5_evaluation_receipt.json').write_text(json.dumps(receipt))
            result = audit.verify_competition_record(root)
            self.assertEqual(result['additional_public_evaluations'][0]['submission_id'], 'later-fixture')
            later_model.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, 'Later competition candidate changed'):
                audit.verify_competition_record(root)
            later_model.write_text('{"fixture": "later"}')
            model.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, 'candidate changed'):
                audit.verify_competition_record(root)

    def test_vm_inventory_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'project'
            evidence = root / 'development_diagnostics/cloud_trials_20261201/evidence'
            evidence.mkdir(parents=True)
            outside = Path(folder) / 'outside.txt'; outside.write_text('fixture')
            manifest = {'files': [{'path': 'raw.csv', 'bytes': outside.stat().st_size,
                                   'sha256': audit.sha(outside)}]}
            (evidence / 'vm_research_manifest.json').write_text(json.dumps(manifest))
            (evidence / 'execution_record.json').write_text(json.dumps(
                {'remote_to_local': {'raw.csv': '../outside.txt'}}))
            with self.assertRaisesRegex(ValueError, 'outside project'):
                audit.verify_vm_inventory(root)

    def test_later_vm_inventory_rejects_changed_evidence_and_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            root = project / 'development_diagnostics/cloud_trials_20261201/parameter_tuning_C'
            root.mkdir(parents=True)
            raw = root / 'run.log'; raw.write_text('fixture log, not an experiment')
            relative = str(raw.relative_to(project))
            record = {'files': {relative: audit.sha(raw)}}
            (root / 'transfer_record.json').write_text(json.dumps(record))
            raw.write_text('corrupted fixture')
            with self.assertRaisesRegex(ValueError, 'C evidence fingerprint differs'):
                audit.verify_parameter_tuning(project)
            outside = project / 'outside.txt'; outside.write_text('fixture')
            record['files'] = {'outside.txt': audit.sha(outside)}
            (root / 'transfer_record.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'outside its run folder'):
                audit.verify_parameter_tuning(project)

    def test_changed_model_and_changed_cutoff_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            release = root / 'release'
            submission = root / 'submission'
            release.mkdir(); submission.mkdir()
            (release / 'model.joblib').write_bytes(b'fake fixture, never loaded')
            lock = {'features': audit.FEATURES,
                    'file_hashes': {'model.joblib': audit.sha(release / 'model.joblib')},
                    'source_hashes': {}, 'models': {'model1': {'threshold': 0.5}}}
            (release / 'snapshot_lock.json').write_text(json.dumps(lock))
            pd.DataFrame({'observation_id': ['fixture1'], 'model1_score': [0.7],
                          'model1_prediction': [1]}).to_csv(submission / 'predictions.csv', index=False)
            receipt = {'rows': 1, 'snapshot_lock_sha256': audit.sha(release / 'snapshot_lock.json'),
                       'predictions_sha256': audit.sha(submission / 'predictions.csv')}
            (submission / 'prediction_receipt.json').write_text(json.dumps(receipt))
            audit.verify_release(root, 'release', 'submission')
            # A changed binary decision must fail even if its CSV receipt is updated.
            frame = pd.read_csv(submission / 'predictions.csv')
            frame['model1_prediction'] = 0
            frame.to_csv(submission / 'predictions.csv', index=False)
            receipt['predictions_sha256'] = audit.sha(submission / 'predictions.csv')
            (submission / 'prediction_receipt.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'binary flags'):
                audit.verify_release(root, 'release', 'submission')
            # A changed model must fail independently of the prediction check.
            (release / 'model.joblib').write_bytes(b'changed fixture')
            with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
                audit.verify_release(root, 'release', 'submission')


    @staticmethod
    def _presentation_fixture(project, fault=None):
        """Write fake two-slide XML: arbitrary prefixes and a nonstandard part name."""
        pns = 'http://schemas.openxmlformats.org/presentationml/2006/main'
        ans = 'http://schemas.openxmlformats.org/drawingml/2006/main'
        rns = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
        relns = 'http://schemas.openxmlformats.org/package/2006/relationships'
        folder = project / 'write_up'; folder.mkdir(exist_ok=True)
        parts = ['slide1.xml', 'dec2_added.xml']
        titles = ['Fixture pipeline', 'M6B evaluation and case review']
        ids = ''.join(f'<x:sldId id="{256+i}" z:id="r{i}"/>' for i in range(2))
        presentation = (f'<x:presentation xmlns:x="{pns}" xmlns:z="{rns}">'
                        f'<x:sldIdLst>{ids}</x:sldIdLst></x:presentation>')
        links = ''.join(f'<Relationship Id="r{i}" Type="{rns}/slide" '
                        f'Target="slides/{part}"/>' for i, part in enumerate(parts))
        with ZipFile(folder / 'Final_Presentation.pptx', 'w') as archive:
            metadata = {'Slides': 2, 'Notes': 2, 'HiddenSlides': 0}
            for fault_name, property_name, wrong_value in [
                    ('metadata_slides', 'Slides', 23), ('metadata_notes', 'Notes', 0),
                    ('metadata_hidden', 'HiddenSlides', 2)]:
                if fault == fault_name:
                    metadata[property_name] = wrong_value
            archive.writestr('docProps/app.xml',
                '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
                + ''.join(f'<{name}>{value}</{name}>' for name, value in metadata.items())
                + '</Properties>')
            archive.writestr('ppt/presentation.xml', presentation)
            archive.writestr('ppt/_rels/presentation.xml.rels',
                             f'<Relationships xmlns="{relns}">{links}</Relationships>')
            for i, (part, title) in enumerate(zip(parts, titles), 1):
                body = '' if fault == 'blank' and i == 2 else escape(title)
                footer_total = 3 if fault == 'footer' else 2
                def shape(text):
                    return f'<x:sp><x:txBody><y:p><y:r><y:t>{text}</y:t></y:r></y:p></x:txBody></x:sp>'
                xml = (f'<x:sld xmlns:x="{pns}" xmlns:y="{ans}"><x:cSld><x:spTree>'
                       + shape(body) + shape(f'{i} / {footer_total}')
                       + '</x:spTree></x:cSld></x:sld>')
                archive.writestr('ppt/slides/' + part, xml)
                archive.writestr('ppt/slides/_rels/' + part + '.rels',
                    f'<Relationships xmlns="{relns}"><Relationship Id="notes" '
                    f'Type="{rns}/notesSlide" Target="../notesSlides/{part}"/></Relationships>')
                note = '' if fault == 'notes' and i == 2 else 'Fixture speaker explanation; not a real defense.'
                archive.writestr('ppt/notesSlides/' + part,
                    f'<x:notes xmlns:x="{pns}" xmlns:y="{ans}"><x:cSld><x:spTree><x:sp>'
                    '<x:nvSpPr><x:nvPr><x:ph type="body"/></x:nvPr></x:nvSpPr>'
                    f'<x:txBody><y:p><y:r><y:t>{note}</y:t></y:r></y:p></x:txBody>'
                    '</x:sp></x:spTree></x:cSld></x:notes>')
        expected = titles + (['Missing third slide'] if fault == 'count' else [])
        if fault == 'title': expected[1] = 'A missing outline title'
        text = f'## Presentation narrative: all {len(expected)} slides\n\n'
        text += '\n'.join(f'| {i} | {title} |' for i, title in enumerate(expected, 1))
        (folder / 'Milestone_7_Integrated_Defense.ipynb').write_text(json.dumps(
            {'cells': [{'cell_type': 'markdown', 'source': text}]}))

    def test_slide_order_and_namespace_uris_support_nonstandard_parts(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder); self._presentation_fixture(project)
            result = audit.verify_presentation(project, required=True)
            self.assertEqual(result['slide_count'], 2)
            self.assertEqual(result['slides_with_content'], 2)
            self.assertEqual(result['slides_with_notes'], 2)
            self.assertEqual(result['visible_slide_count'], 2)
            self.assertEqual(result['hidden_slide_count'], 0)
            self.assertEqual(result['document_properties'], {'Slides': 2, 'Notes': 2, 'HiddenSlides': 0})
            self.assertTrue(result['m7_outline_matched'])
            self.assertEqual(result['nonstandard_slide_parts'], ['ppt/slides/dec2_added.xml'])

    def test_valid_zip_cannot_hide_blank_notes_or_inconsistent_slide_content(self):
        # Each fixture is a fresh, structurally readable ZIP. Refingerprinting it
        # must not turn missing content, notes or slides into a passing result.
        for fault, message in [('blank', 'blank or footer-only'),
                               ('notes', 'empty speaker-notes'),
                               ('footer', 'footer numbering'),
                               ('count', 'Deck and M7 slide counts'),
                               ('title', 'outline title is missing'),
                               ('metadata_slides', 'metadata Slides'),
                               ('metadata_notes', 'metadata Notes'),
                               ('metadata_hidden', 'metadata HiddenSlides')]:
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as folder:
                project = Path(folder); self._presentation_fixture(project, fault)
                with self.assertRaisesRegex(ValueError, message):
                    audit.verify_presentation(project, required=True)


if __name__ == '__main__':
    unittest.main()
