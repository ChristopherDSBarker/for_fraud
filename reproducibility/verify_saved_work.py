"""Verify existing evidence without training or opening blind features/outcomes.

Run from any folder: python /path/to/reproducibility/verify_saved_work.py
PASS means the named engineering check passed, not that the project is complete.
This program prints JSON to the terminal and never writes project files.
"""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import posixpath
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

try:
    from reproducibility.handout_policy import HANDOUT_COPIES, handout_digest, is_handout_pdf
except ModuleNotFoundError as error:
    if error.name != 'reproducibility':
        raise
    from handout_policy import HANDOUT_COPIES, handout_digest, is_handout_pdf

PROJECT = Path(__file__).resolve().parents[1]
FEATURES = ['accounts_receivable', 'asset_growth', 'roa', 'accruals']
RELEASES = [
    ('original', 'completion_m4_m7/snapshot_release_v2', 'completion_m4_m7/blind_submission'),
    ('capacity_revision', 'revision_20261117/capacity_release',
     'revision_20261117/capacity_blind_submission'),
]


def sha(path):
    """A fingerprint changes if even one byte of a saved file changes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    # Explicit exceptions still work when Python is launched with optimization.
    if not condition:
        raise ValueError(message)


def verify_protected_file(project, name, expected):
    """Verify research files in the historical inventory and their release links."""
    # Finder can rewrite this directory-view cache without changing research evidence.
    if Path(name).name == '.DS_Store':
        return
    if name in HANDOUT_COPIES:
        require(handout_digest(project, name) == expected, 'Handout fingerprint differs: ' + name)
        return
    path = project / name
    if name != 'artifacts/m5_development/development_manifest.json' or sha(path) == expected:
        require(sha(path) == expected, 'Protected evidence changed: ' + name)
        return

    release = Path(RELEASES[0][1])
    historical = release / 'original_development_manifest.json'
    require(sha(project / historical) == expected, 'Historical development manifest changed')
    lock_path = release / 'snapshot_lock.json'
    lock = json.loads((project / lock_path).read_text())
    current = json.loads(path.read_text())
    original = json.loads((project / historical).read_text())
    link = current.pop('release_record')
    require(current.pop('historical_development_state') == original['state']
            and current['state'] == lock['state'] == 'LOCKED_RETROSPECTIVE_SNAPSHOT',
            'Development and snapshot states differ')
    current['state'] = original['state']
    if 'historical_freeze_gate' in current:
        require('freeze_gate' not in current, 'Historical approval gate is also listed as active')
        current['freeze_gate'] = current.pop('historical_freeze_gate')
    require(current == original, 'Historical development settings changed')
    receipt_path = Path(RELEASES[0][2]) / 'prediction_receipt.json'
    require(link['snapshot_lock'] == lock_path.as_posix()
            and link['snapshot_lock_sha256'] == sha(project / lock_path)
            and link['locked_utc'] == lock['locked_utc']
            and link['historical_development_manifest'] == historical.as_posix()
            and link['prediction_receipt'] == receipt_path.as_posix()
            and link['approvals_record'] == 'release_approvals.json',
            'Current release record differs from sealed evidence')
    receipt = json.loads((project / receipt_path).read_text())
    require(receipt['snapshot_lock_sha256'] == link['snapshot_lock_sha256'],
            'Current snapshot link differs from the prediction receipt')


def verify_release(project, release_name, submission_name):
    """Check the lock, linked receipt, IDs, probabilities and frozen cutoffs.

    Read preserved predictions only. Do not reopen the blind input to score it.
    A matching local receipt proves preservation, not an external upload.
    """
    release = project / release_name
    submission = project / submission_name
    lock = json.loads((release / 'snapshot_lock.json').read_text())
    receipt = json.loads((submission / 'prediction_receipt.json').read_text())
    require(lock['features'] == FEATURES, 'Frozen feature list differs')
    for name, expected in lock['file_hashes'].items():
        require(sha(release / name) == expected, f'Frozen file changed: {name}')
    for name, expected in lock['source_hashes'].items():
        require(sha(project / 'Account_CS_data' / name) == expected,
                f'Development source changed: {name}')
    require(sha(release / 'snapshot_lock.json') == receipt['snapshot_lock_sha256'],
            'Receipt does not match this release')
    require(sha(submission / 'predictions.csv') == receipt['predictions_sha256'],
            'Preserved predictions changed')
    predictions = pd.read_csv(submission / 'predictions.csv')
    require(len(predictions) == receipt['rows'], 'Prediction row count differs')
    require(predictions.observation_id.notna().all()
            and predictions.observation_id.is_unique, 'Prediction IDs invalid')
    require('AAER_related' not in predictions, 'Unexpected outcome in blind predictions')
    for model, settings in lock['models'].items():
        scores = predictions[f'{model}_score']
        require(np.isfinite(scores).all() and scores.between(0, 1).all(),
                f'{model}: invalid probability')
        require(np.array_equal((scores >= settings['threshold']).astype(int),
                               predictions[f'{model}_prediction']),
                f'{model}: binary flags differ from frozen cutoff')
    return {'rows': len(predictions), 'thresholds': {
        model: item['threshold'] for model, item in lock['models'].items()},
        'blind_data_read_at_lock': lock.get('blind_data_read_at_lock'),
        'external_submission_verified': False}


def verify_validation(project):
    """Recalculate published validation metrics from saved scores, without fit()."""
    folder = project / 'artifacts/m5_development'
    predictions = pd.read_csv(folder / 'validation_predictions.csv')
    published = pd.read_csv(folder / 'validation_metrics.csv').set_index('model')
    supplied = pd.read_csv(project / 'Account_CS_data/validation.csv')
    require(predictions.observation_id.is_unique
            and set(predictions.observation_id) == set(supplied.observation_id),
            'Validation predictions must cover the supplied observations exactly')
    expected_y = supplied.set_index('observation_id').AAER_related.loc[predictions.observation_id].to_numpy()
    y = predictions.AAER_related
    require(np.array_equal(y.to_numpy(), expected_y),
            'Saved validation labels do not match the faculty source by observation ID')
    require(y.notna().all() and set(y.unique()) == {0, 1}, 'Validation labels invalid')
    results = []
    for model, row in published.iterrows():
        scores = predictions[f'{model}_score']
        flags = (scores >= row.threshold).astype(int)
        require(np.array_equal(flags, predictions[f'{model}_yhat']),
                f'{model}: saved validation flags differ')
        tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
        measured = dict(average_precision=average_precision_score(y, scores),
                        auroc=roc_auc_score(y, scores),
                        precision=precision_score(y, flags, zero_division=0),
                        recall=recall_score(y, flags, zero_division=0),
                        f1=f1_score(y, flags, zero_division=0),
                        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
        for name, value in measured.items():
            require(np.isclose(value, row[name], atol=1e-12, rtol=0),
                    f'{model}: published {name} differs from saved predictions')
        results.append(dict(model=model, **measured))
    return results


def check_packages(project):
    """Compare bytes rather than modification dates; older files can be correct."""
    results = []
    manifest = json.loads((project / 'submission/Repository_Manifest.json').read_text())
    for filename, expected in manifest['package_sha256'].items():
        require(sha(project / 'submission' / filename) == expected,
                f'Package fingerprint differs: {filename}')
    for filename in ['Integrated_Project_Report.pdf', 'Final_Presentation.pptx']:
        # Export copies exist in the working repo. A downloaded handoff may have
        # only submission exports; their manifest fingerprints were checked above.
        working_export = project / 'write_up' / filename
        if working_export.is_file():
            require((project / 'submission' / filename).read_bytes() == working_export.read_bytes(),
                    f'Submission copy is stale: {filename}')
    for filename in ['Source_Code.zip', 'Supporting_Artifacts.zip']:
        with zipfile.ZipFile(project / 'submission' / filename) as archive:
            require(archive.testzip() is None, f'ZIP corruption: {filename}')
            names = archive.namelist()
            require(len(names) == len(set(names)), f'Duplicate ZIP entries: {filename}')
            require(not any(is_handout_pdf(name) for name in names),
                    f'Course handout PDF is bundled in {filename}')
            expected_members = manifest['archive_members'][filename]
            require(set(names) == set(expected_members), f'Archive membership differs: {filename}')
            for name in names:
                if name.endswith('/'):
                    continue
                source = (project / name).resolve()
                require(project.resolve() in source.parents, 'ZIP path escapes project')
                require(source.is_file(), f'Archived source is missing: {name}')
                require(archive.read(name) == source.read_bytes(), f'Stale ZIP entry: {name}')
                require(sha(source) == expected_members[name], f'Archived fingerprint differs: {name}')
            results.append({'archive': filename, 'entries': len(names), 'matches_repo': True})
    for name, expected in manifest.get('auxiliary_exports', {}).items():
        source = (project / name).resolve()
        require(project.resolve() in source.parents and source.is_file(), 'Missing auxiliary export: ' + name)
        require(sha(source) == expected, 'Stale auxiliary export: ' + name)
    return results



def verify_presentation(project, required=False):
    """Check ordered slide content, notes and numbering, not just ZIP hashes.

    XML prefixes (p/a versus ns0/ns1) and ZIP filenames do not define slide
    numbers. Follow presentation relationships and match expanded namespace URIs.
    This checks saved content; rendering and an actual defense remain separate.
    """
    project = Path(project)
    path = next((project / folder / 'Final_Presentation.pptx'
                 for folder in ['write_up', 'submission']
                 if (project / folder / 'Final_Presentation.pptx').is_file()), None)
    if path is None:
        require(not required, 'Presentation final deliverable is missing')
        return {'checked': False,
                'scope': 'Separate final deck is absent from this extracted support tree'}
    ns = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
          'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
          'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    outline = []
    notebook = project / 'write_up/Milestone_7_Integrated_Defense.ipynb'
    if notebook.is_file():
        for cell in json.loads(notebook.read_text())['cells']:
            source = cell.get('source', '')
            text = ''.join(source) if isinstance(source, list) else source
            if text.startswith('## Presentation narrative: all '):
                outline = [(int(n), title.strip()) for n, title in re.findall(
                    r'^\|\s*(\d+)\s*\|\s*([^|]+)\|', text, re.MULTILINE)]
                declared = re.search(r'all (\d+) slides', text)
                require(declared is not None and len(outline) == int(declared[1]),
                        'M7 presentation outline count differs')
                require([n for n, _ in outline] == list(range(1, len(outline) + 1)),
                        'M7 presentation outline numbering differs')
                break
    normalize = lambda text: ''.join(c for c in unicodedata.normalize(
        'NFKD', text).casefold() if c.isalnum())
    defense_script = []
    if notebook.is_file():
        for cell in json.loads(notebook.read_text())['cells']:
            source = cell.get('source', '')
            text = ''.join(source) if isinstance(source, list) else source
            if text.startswith('## Defense preparation: complete speaking script'):
                defense_script = [(int(n), paragraph.strip()) for n, paragraph in re.findall(
                    r'^### Slide (\d+):[^\n]*\n\n(.*?)(?=\n\n###|\Z)', text, re.MULTILINE | re.DOTALL)]
                require(defense_script and [n for n, _ in defense_script] == list(range(1, len(defense_script)+1)),
                        'Defense script numbering differs')
                break
    expected_script = (json.loads(notebook.read_text()).get('metadata', {}).get('defense_script_expected')
                       if notebook.is_file() else None)
    if expected_script is not None:
        require(len(defense_script) == expected_script, 'Expected complete defense script is missing')
    records = []
    hidden_slides = 0
    document_properties = {}
    with zipfile.ZipFile(path) as archive:
        def resolve(owner, relationship):
            require(relationship.get('TargetMode') != 'External',
                    'External slide/notes relationship is not self-contained')
            target = relationship['Target']
            part = (target.lstrip('/') if target.startswith('/') else
                    posixpath.normpath(posixpath.join(posixpath.dirname(owner), target)))
            require(not part.startswith('../') and part in archive.namelist(),
                    'Presentation relationship target is missing: ' + part)
            return part

        def relationships(owner):
            part = posixpath.join(posixpath.dirname(owner), '_rels',
                                 posixpath.basename(owner) + '.rels')
            require(part in archive.namelist(), 'Missing presentation relationships: ' + part)
            return {item.attrib['Id']: item.attrib
                    for item in ET.fromstring(archive.read(part))}

        owner = 'ppt/presentation.xml'
        ordered = ET.fromstring(archive.read(owner)).findall('p:sldIdLst/p:sldId', ns)
        require(bool(ordered), 'Presentation has no ordered slides')
        if outline:
            require(len(ordered) == len(outline), 'Deck and M7 slide counts differ')
        if defense_script:
            require(len(ordered) == len(defense_script), 'Deck and defense script counts differ')
        links = relationships(owner)
        for number, item in enumerate(ordered, 1):
            part = resolve(owner, links[item.attrib['{' + ns['r'] + '}id']])
            root = ET.fromstring(archive.read(part))
            hidden_slides += root.get('show', '1').lower() in ['0', 'false']
            tree = root.find('p:cSld/p:spTree', ns)
            require(tree is not None, f'Slide {number}: no shape tree')
            shape_tags = {'{' + ns['p'] + '}' + t for t in
                          ['sp', 'pic', 'graphicFrame', 'grpSp', 'cxnSp', 'contentPart']}
            shapes = [node for node in tree if node.tag in shape_tags]
            text = [node.text or '' for node in tree.findall('.//a:t', ns)]
            content = [t for t in text if not re.fullmatch(r'\s*\d+\s*/\s*\d+\s*', t)]
            require(bool(shapes) and any(t.strip() for t in content),
                    f'Slide {number}: blank or footer-only content')
            require(any(re.fullmatch(r'\s*' + str(number) + r'\s*/\s*' +
                                     str(len(ordered)) + r'\s*', t) for t in text),
                    f'Slide {number}: footer numbering differs from ordered slide count')
            if outline:
                require(normalize(outline[number - 1][1]) in normalize(' '.join(content)),
                        f'Slide {number}: M7 outline title is missing')
            note_links = [r for r in relationships(part).values()
                          if r.get('Type', '').endswith('/notesSlide')]
            require(len(note_links) == 1, f'Slide {number}: missing/ambiguous notes relationship')
            note_part = resolve(part, note_links[0])
            notes_root = ET.fromstring(archive.read(note_part))
            notes = []
            for shape in notes_root.findall('.//p:sp', ns):
                placeholder = shape.find('p:nvSpPr/p:nvPr/p:ph', ns)
                if placeholder is not None and placeholder.get('type') == 'body':
                    notes.extend(node.text or '' for node in shape.findall('.//a:t', ns))
            notes_text = '\n'.join(notes)
            require(any(c.isalpha() for c in notes_text),
                    f'Slide {number}: empty speaker-notes body')
            if defense_script:
                require(normalize(defense_script[number-1][1]) in normalize(notes_text),
                        f'Slide {number}: defense paragraph differs from speaker notes')
            records.append({'number': number, 'part': part, 'shapes': len(shapes),
                            'content_characters': len(' '.join(content)),
                            'notes_characters': len(notes_text)})
        # Exporter metadata can contradict valid slide/notes parts. Compare its
        # counts with the actual ordered content; hashes alone cannot catch this.
        if 'docProps/app.xml' in archive.namelist():
            properties = ET.fromstring(archive.read('docProps/app.xml'))
            property_ns = '{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}'
            for name, expected in [('Slides', len(records)), ('Notes', len(records)),
                                   ('HiddenSlides', hidden_slides)]:
                node = properties.find(property_ns + name)
                if node is not None:
                    try:
                        actual = int(node.text)
                    except (TypeError, ValueError):
                        raise ValueError('Presentation metadata ' + name + ' is not an integer')
                    require(actual == expected,
                            f'Presentation metadata {name}: {actual} differs from actual {expected}')
                    document_properties[name] = actual
    return {'checked': True, 'sha256': sha(path), 'slide_count': len(records),
            'slides_with_content': len(records), 'slides_with_notes': len(records),
            'visible_slide_count': len(records) - hidden_slides,
            'hidden_slide_count': hidden_slides,
            'document_properties': document_properties,
            'footers_match_slide_count': True, 'm7_outline_matched': bool(outline),
            'defense_script_matched': bool(defense_script),
            'slides_7_21_22': [r for r in records if r['number'] in [7, 21, 22]],
            'nonstandard_slide_parts': [r['part'] for r in records
                                       if not re.fullmatch(r'ppt/slides/slide\d+\.xml', r['part'])],
            'scope': 'Saved slide/notes content and numbering; not visual-layout or live-defense evidence'}


def verify_competition_record(project):
    """Check the saved public receipt against its candidate, not frozen releases."""
    root = Path(project) / 'development_diagnostics/cloud_trials_20261201'
    path = root / 'evidence/team5_evaluation_receipt.json'
    if not path.is_file():
        return {'external_acceptance': 'not verified', 'handout_completion_dependency': False}
    receipt = json.loads(path.read_text())
    require(receipt['status'] == 'Completed' and receipt['exit_code'] == 0,
            'Competition evaluation is not completed')
    for file, key, prefix in [
        (root / 'evidence/batch_A/model.json', 'local_model_sha256', 'model_sha256_display_prefix'),
        (root / 'predict.py', 'local_predict_sha256', 'predict_sha256_display_prefix')]:
        require(file.is_file() and sha(file) == receipt[key], 'Competition candidate changed')
        require(receipt[key].startswith(receipt[prefix]), 'Service file prefix differs')
    require(all(np.isfinite(v) for v in receipt['public_metrics'].values()),
            'Invalid public metrics')
    result = {'external_acceptance': 'Completed public evaluation documented',
            'candidate': 'A22; separate from the two preserved project classifiers',
            'submission_id': receipt['submission_id'],
            'public_rows': receipt['public_scored_rows'],
            'input_rows': receipt['input_rows_processed'],
            'public_metrics': receipt['public_metrics'], 'threshold': receipt['threshold'],
            'evidence_scope': 'Saved service receipt and matching displayed file-hash prefixes; no row labels',
            'handout_completion_dependency': False}
    # Source: the same saved receipt includes the later B29 service observation.
    # Retain A22's existing fields for callers; report B29 separately, never as
    # performance of the frozen 339-row project pair or a proven improvement.
    later = receipt.get('batch_B_public_evaluation')
    if later:
        require(later['status'] == 'Completed' and later['exit_code'] == 0,
                'Later competition evaluation is not completed')
        for file, key, prefix in [
            (root / 'evidence/batch_B/model.json', 'local_model_sha256', 'model_sha256_display_prefix'),
            (root / 'predict.py', 'local_predict_sha256', 'predict_sha256_display_prefix')]:
            require(file.is_file() and sha(file) == later[key], 'Later competition candidate changed')
            require(later[key].startswith(later[prefix]), 'Later service file prefix differs')
        require(all(np.isfinite(v) for v in later['public_metrics'].values()),
                'Invalid later public metrics')
        result['additional_public_evaluations'] = [{
            'candidate': 'B29; separate competition candidate',
            'submission_id': later['submission_id'],
            'public_rows': later['public_scored_rows'],
            'input_rows': later['input_rows_processed'],
            'public_metrics': later['public_metrics'], 'threshold': later['threshold'],
            'evidence_scope': later.get('provenance', 'Saved service receipt; no row labels')}]
    latest = verify_top5_public_results(project)
    if latest:
        result['december_3_exploratory_evaluations'] = latest
        result['latest_best_public_ap'] = latest['best_public_ap']
    return result


def verify_case_assignments(project):
    """Verify four distinct FP/FN validation examples against the frozen scores."""
    path = Path(project) / 'write_up/Milestone_7_Integrated_Defense.ipynb'
    if not path.is_file():
        return {'documented': False}
    notebook = json.loads(path.read_text())
    metadata = notebook.get('metadata', {})
    selectable = 'defense_cases' in metadata
    plan = metadata.get('defense_cases' if selectable else 'case_assignments', [])
    if not plan:
        return {'documented': False}
    require(len(plan) == 4, 'The defense must document four validation errors')
    if not selectable:
        require({v['student'] for v in plan} == {'Student 1', 'Student 2', 'Student 3', 'Student 4'},
                'Case assignments must cover four different students')
    require(len({v['observation_id'] for v in plan}) == 4,
            'Case assignments must use four distinct observations')
    predictions = pd.read_csv(Path(project) / 'artifacts/m5_development/validation_predictions.csv').set_index('observation_id')
    for item in plan:
        row = predictions.loc[item['observation_id']]
        actual = 'FN' if row.AAER_related == 1 and row.model2_yhat == 0 else 'FP' if row.AAER_related == 0 and row.model2_yhat == 1 else 'correct'
        require(item['error_type'] in ['FP', 'FN'] and item['error_type'] == actual,
                'Assigned case is not the stated FP/FN error')
        require(int(row.model2_yhat) == int(row.model2_score >= 0.17),
                'Assigned case differs from the fixed original cutoff')
    return {'documented': True, 'distinct_errors': 4,
            **({} if selectable else {'students': 4}),
            'false_positives': sum(v['error_type'] == 'FP' for v in plan),
            'false_negatives': sum(v['error_type'] == 'FN' for v in plan),
            'scope': 'Original-forest validation examples for defense preparation'}


def verify_top5_public_results(project):
    """Verify saved public observations and exact local ZIPs; no live score claim."""
    root = Path(project) / 'competition_submission/top5_20261203'
    receipt_path = root / 'Submission_Results.json'
    if not receipt_path.is_file():
        return None
    receipt = json.loads(receipt_path.read_text())
    table = pd.read_csv(Path(project) / 'development_diagnostics/cloud_trials_20261203/all_150_trial_metrics.csv')
    leaders = table.sort_values(['ap', 'trial'], ascending=[False, True]).head(5)
    candidates = receipt['candidates']
    require([v['trial'] for v in candidates] == leaders.trial.tolist(),
            'Latest public candidates differ from fixed development top five')
    for item, row in zip(candidates, leaders.to_dict('records')):
        require(item['public_status'] == 'Completed' and item['exit_code'] == 0,
                'Latest public evaluation incomplete')
        require(item['public_rows'] == 302 and item['predicted_input_rows'] == 606,
                'Latest public population differs')
        require(abs(item['saved_oof_ap'] - row['ap']) <= 1e-12,
                'Latest development AP differs')
        package = root / item['package']
        require(package.parent == root and sha(package) == item['package_sha256'],
                'Latest competition ZIP fingerprint differs')
        with zipfile.ZipFile(package) as archive:
            require(set(archive.namelist()) == {'predict.py', 'model.json'},
                    'Latest competition ZIP members differ')
            for name, field, prefix in [('model.json', 'model_sha256', 'server_model_sha256_displayed_prefix'),
                                        ('predict.py', 'predict_sha256', 'server_predict_sha256_displayed_prefix')]:
                digest = hashlib.sha256(archive.read(name)).hexdigest()
                require(digest == item[field] and digest.startswith(item[prefix]),
                        'Latest candidate/server file hash prefix differs')
            model = json.loads(archive.read('model.json'))
            require(model['transform']['fields'] == item['specification']['fields'],
                    'Latest candidate feature list differs')
        require(all(np.isfinite(v) for v in item['public_metrics'].values()),
                'Latest public metrics are nonfinite')
        require(0 <= item['public_metrics']['average_precision'] <= 1,
                'Latest public AP invalid')
    best = max(candidates, key=lambda v: v['public_metrics']['average_precision'])
    require(best['public_metrics']['average_precision'] == receipt['dashboard']['best_public_ap'],
            'Latest public best differs from saved dashboard')
    return {'completed': len(candidates), 'best_trial': best['trial'],
            'best_public_ap': best['public_metrics']['average_precision'],
            'previous_B29_public_ap': receipt['dashboard']['previous_best_public_ap'],
            'scope': 'Saved December 3 displayed public results and local full hashes; server prefixes only, no hidden labels or private-score claim'}


def verify_vm_inventory(project):
    """Require every exported VM file, including raw logs, in local research."""
    project = Path(project).resolve()
    root = project / 'development_diagnostics/cloud_trials_20261201/evidence'
    manifest_path = root / 'vm_research_manifest.json'
    if not manifest_path.is_file():
        return {'archive_verified': False}
    manifest = json.loads(manifest_path.read_text())
    record = json.loads((root / 'execution_record.json').read_text())
    for item in manifest['files']:
        path = (project / record['remote_to_local'][item['path']]).resolve()
        require(project in path.parents and path.is_file(), 'VM evidence missing or outside project')
        require(path.stat().st_size == item['bytes'] and sha(path) == item['sha256'],
                'VM evidence fingerprint differs: ' + item['path'])
    return {'archive_verified': True, 'files': len(manifest['files']),
            'configurations': record['executed_configurations'],
            'fold_fits': record['executed_fold_fits'],
            'raw_score_records': record['verification']['raw_score_records'],
            'scope': 'Original two 30-configuration batches and their 41-file export; raw-score metric recomputation is in M5. Later C run is checked separately.'}


def verify_parameter_tuning(project):
    """Verify the later C export without fitting or opening blind observations."""
    project = Path(project).resolve()
    root = project / 'development_diagnostics/cloud_trials_20261201/parameter_tuning_C'
    if not (root / 'transfer_record.json').is_file():
        return {'archive_verified': False, 'scope': 'No later C transfer record supplied'}
    transfer = json.loads((root / 'transfer_record.json').read_text())
    # Source: exact downloaded inventory. Resolve paths before reading them.
    for name, expected in transfer['files'].items():
        path = (project / name).resolve()
        require(root in path.parents and path.is_file(), 'C evidence missing or outside its run folder')
        require(sha(path) == expected, 'C evidence fingerprint differs: ' + name)
    receipt = json.loads((root / 'evidence/receipt.json').read_text())
    require(receipt['state'] == 'COMPLETED', 'C experiment is not completed')
    require(receipt['training_sha256'] == sha(project / 'Account_CS_data/train.csv'),
            'C training source differs')
    return {'archive_verified': True, 'files': len(transfer['files']),
            'configurations': receipt['configurations'], 'fits': receipt['fits'],
            'selected_development_candidate': receipt['selected'],
            'nested_summary': receipt['nested_summary'],
            'conditional_intervals': receipt['conditional_intervals'],
            'same_input_export_max_error': receipt['full_train_export_max_error'],
            'submitted': receipt['submitted'],
            'vm_last_recorded_state': transfer['vm_last_observed_state'],
            'scope': 'Saved file integrity and receipt values; M5 recomputes raw-score metrics. Finite search, not exhaustive development or proof that improvement is impossible.'}


def verify_challenger_search(project):
    """Recompute the December 3 rankings from saved arrays, without fitting.

    Hashes preserve raw provenance. The metric loop also catches a stale summary
    even when its text looks plausible. Bootstrap bounds remain conditional saved
    evidence; this check does not rerun the search or imply blind accuracy.
    """
    project = Path(project).resolve()
    root = project / 'development_diagnostics/cloud_trials_20261203'
    receipt = json.loads((root / 'verification_receipt.json').read_text())
    evidence = root / 'vm_evidence/cs330-challengers-20261203'
    for name, expected in receipt['source_files'].items():
        path = (evidence / name).resolve()
        require(evidence.resolve() in path.parents and path.is_file(),
                'Challenger evidence missing or outside its run folder: ' + name)
        require(sha(path) == expected, 'Challenger evidence fingerprint differs: ' + name)
    results = evidence / 'results'
    protocol = json.loads((results / 'protocol.json').read_text())
    require(sha(project / 'Account_CS_data/train.csv') == protocol['training_sha256'],
            'Challenger training source differs')
    y = pd.read_csv(project / 'Account_CS_data/train.csv').AAER_related.to_numpy()
    require(len(protocol['specifications']) == 150, 'Challenger protocol budget differs')
    def metrics(scores):
        require(scores.shape == (5, len(y)) and np.isfinite(scores).all(),
                'Challenger OOF population differs')
        return (float(np.mean([average_precision_score(y, row) for row in scores])),
                float(np.mean([roc_auc_score(y, row) for row in scores])))
    with np.load(results / 'baselines.npz') as arrays:
        baselines = {name: metrics(arrays[name]) for name in arrays.files}
    total = 0
    for batch in range(1, 6):
        folder = results / f'pass_{batch}'
        summary = pd.read_csv(folder / 'summary.csv')
        run_receipt = json.loads((folder / 'receipt.json').read_text())
        expected = {item['trial'] for item in protocol['specifications'] if item['batch'] == batch}
        require(len(summary) == 30 and set(summary.trial) == expected,
                'Challenger pass inventory differs')
        for row in summary.itertuples():
            with np.load(folder / (row.trial + '.npz')) as arrays:
                ap, auc = metrics(arrays['scores'])
            require(abs(ap-row.ap) < 1e-12 and abs(auc-row.auroc) < 1e-12,
                    'Challenger saved metrics differ: ' + row.trial)
            total += 1
        best = summary.sort_values(['ap', 'trial'], ascending=[False, False]).iloc[0]
        require(best.trial == run_receipt['best']['trial'] and
                abs(best.ap-run_receipt['best']['ap']) < 1e-12,
                'Challenger selected-trial receipt differs')
        for name, comparison in run_receipt['comparisons'].items():
            ap, auc = baselines[name]
            require(abs(ap-comparison['baseline_ap']) < 1e-12 and
                    abs(auc-comparison['baseline_auroc']) < 1e-12 and
                    abs(best.ap-ap-comparison['ap_gain']) < 1e-12,
                    'Challenger matched reference differs')
        eligible = all(item['gate'] and item['adjusted_lower'] is not None and
                       item['adjusted_lower'] > 0 and
                       best.auroc >= item['baseline_auroc']
                       for item in run_receipt['comparisons'].values())
        require(eligible == run_receipt['eligible_for_submission'] and not eligible,
                'Challenger promotion status differs')
    for name, expected in json.loads((root / 'protected_baseline.json').read_text()).items():
        verify_protected_file(project, name, expected)
    return {'trials_recomputed': total, 'reference_arms': len(baselines),
            'metric_tolerance': 1e-12, 'eligible_passes': 0,
            'models_fitted': False, 'blind_data_read': False,
            'scope': 'Saved OOF metrics and conditional promotion receipts, no independent bootstrap or hidden-public confirmation'}


def verify_requirement_map(project):
    """Check rubric inventory and evidence links, without awarding rubric credit."""
    project = Path(project).resolve()
    path = project / 'reproducibility/Handout_72_Criterion_Evidence.csv'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {f'R{i:02d}' for i in range(1, 73)}
    require(len(rows) == 72 and {r['criterion_id'] for r in rows} == expected,
            'Rubric inventory must contain each R01-R72 exactly once')
    totals = Counter()
    external_paths = set()
    for row in rows:
        require(row['course'] in {'Accounting', 'CS330'}, 'Unknown rubric course')
        require(row['requirement'].strip() and row['evidence_scope'].strip(),
                'Missing requirement or evidence scope')
        points = int(row['points_as_printed'])
        require(points > 0 and 1 <= int(row['handout_page']) <= 11,
                'Invalid printed rubric points or page')
        totals[row['course']] += points
        names = [name.strip() for name in row['evidence_paths'].split(';')]
        for name in names:
            target = (project / name).resolve()
            require(name and project in target.parents,
                    row['criterion_id'] + ': missing or unsafe evidence path: ' + name)
            if name in HANDOUT_COPIES and not target.is_file():
                handout_digest(project, name)
                external_paths.add(name)
            else:
                require(target.is_file(),
                        row['criterion_id'] + ': missing or unsafe evidence path: ' + name)
    require(dict(totals) == {'Accounting': 98, 'CS330': 100},
            'Printed rubric totals differ from the reviewed handout')
    return {'rows': len(rows), 'status_counts': dict(Counter(r['status'] for r in rows)),
            'printed_points': dict(totals), 'evidence_paths_exist': not external_paths,
            'external_reference_paths': sorted(external_paths),
            'scope': 'Inventory and links only. EVIDENCED may be partial; no grade or completion inferred.',
            'authority_discrepancy': 'Accounting feature rows total 23 under a 25-point heading; preserve printed values.'}


def verify_blind_population(project, development_ids):
    """Verify the controlled comparison from saved IDs without reading blind X/Y."""
    populations = []
    for role, _, submission in RELEASES:
        ids = pd.read_csv(Path(project) / submission / 'predictions.csv',
                          dtype={'observation_id': 'string'}, skip_blank_lines=False).observation_id
        require(ids.notna().all() and ids.is_unique
                and ids.str.strip().ne('').all(), role + ': invalid blind IDs')
        population = set(ids)
        require(not population.intersection(development_ids),
                role + ': blind IDs overlap development observations')
        populations.append(population)
    require(all(ids == populations[0] for ids in populations[1:]),
            'Preserved releases do not cover the same blind observations')
    return {'rows_per_release': len(populations[0]), 'same_observations': True,
            'development_id_overlap': 0,
            'scope': 'Saved prediction identifiers only; no blind features or outcomes opened'}


def count_solutions(n, m):
    """Enumerate integer confusion counts compatible with rounded metrics."""
    pr, complete = [], []
    for tp in range(1, n + 1):
        for fp in range(n - tp + 1):
            if abs(tp / (tp + fp) - m['precision']) >= .00005:
                continue
            for fn in range(n - tp - fp + 1):
                if abs(tp / (tp + fn) - m['recall']) >= .00005:
                    continue
                tn = n - tp - fp - fn
                counts = [tp, fp, fn, tn]; pr.append(counts)
                if tn + fp and abs(2 * tp / (2 * tp + fp + fn) - m['f1']) < .00005 and abs(.5 * (tp / (tp + fn) + tn / (tn + fp)) - m['balanced_accuracy']) < .00005:
                    complete.append(counts)
    return pr, complete


def verify_aggregate_reveal(project):
    """Enumerate rounded-metric count solutions without inferring any row label."""
    path = Path(project) / 'competition_submission/top5_20261203/Aggregate_Reveal_Verification.json'
    record = json.loads(path.read_text())
    source = Path(project) / record['source']
    require(sha(source) == record['source_sha256'], 'Public receipt changed')
    receipt = json.loads(source.read_text())['candidates'][0]
    require(receipt['trial'] == 'P5_10' and receipt['public_metrics'] == record['reported_metrics'], 'Wrong aggregate source')
    n = record['public_rows']
    pr, complete = count_solutions(n, record['reported_metrics'])
    require(pr == record['precision_recall_solutions'], 'P/R enumeration differs')
    require(complete == record['all_metric_solutions'] == [[7, 19, 69, 207]], 'Aggregate reconstruction differs')
    return dict(candidate='P5_10',public_rows=n,derived_counts=dict(zip(['TP','FP','FN','TN'],complete[0])),precision_recall_only_solutions=len(pr),all_reported_classification_metric_solutions=len(complete),row_level_labels=False,frozen_pair_evaluated=False,scope=record['derivation_assumptions'])


def verify_frozen_adapter_readiness(project):
    """Check portable adapters against sealed model hashes, without scoring blind X."""
    project = Path(project); folder = project / 'competition_submission'
    lock = json.loads((project / 'completion_m4_m7/snapshot_release_v2/snapshot_lock.json').read_text())
    records = []
    for model, package, receipt in [('model2', 'Original_Forest_Submission.zip', 'Adapter_Verification.json'), ('model1', 'Original_Logistic_Submission.zip', 'Logistic_Adapter_Verification.json')]:
        r = json.loads((folder / receipt).read_text())
        require(r['source_model_sha256'] == lock['models'][model]['model_sha256'], 'Adapter source differs from frozen model')
        require(sha(folder / package) == r['zip_sha256'], 'Frozen adapter ZIP changed')
        require(r['validation_rows'] == 277 and r['validation_max_abs_score_difference'] <= 1e-12, 'Adapter validation parity failed')
        with zipfile.ZipFile(folder / package) as z:
            for name, digest in r['file_sha256'].items():
                require(hashlib.sha256(z.read(name)).hexdigest() == digest, 'Adapter member hash differs')
        records.append(dict(model=model,package=package,validation_max_abs_difference=r['validation_max_abs_score_difference'],external_upload_performed=r['external_upload_performed']))
    return dict(adapters=records, server_cutoff=.5,
                project_cutoffs={k: v['threshold'] for k, v in lock['models'].items()},
                scope='Pre-upload local parity and sealed-source linkage. See the December 4 evaluation for server results.')


def verify_original_public_evaluation(project):
    """Validate both saved receipts and reproduce their aggregate confusion counts."""
    folder = project / 'competition_submission'
    record = json.loads((folder / 'Frozen_Pair_Public_Evaluation.json').read_text())
    require(record['status'] == 'COMPLETED_PUBLIC_SUBSET', 'Original-pair public evaluation incomplete')
    rows = record['public_rows']
    cutoffs = record['project_cutoffs']
    require(rows == 302 and record['processed_rows_per_model'] == 606,
            'Original-pair competition populations differ')
    require(cutoffs == {'logistic': .19, 'forest': .17}
            and record['service_secondary_metric_cutoff'] == .5,
            'Original-pair service or project cutoff differs')
    by_model = {entry['model']: entry for entry in record['adapters']}
    require(len(record['adapters']) == 2 and set(by_model) == {'forest', 'logistic'},
            'Original-pair receipt must cover both models')
    metrics = {}
    for model, entry in by_model.items():
        require(entry['public_evaluation_status'] == 'COMPLETED' and entry['exit_code'] == 0,
                model + ': saved evaluation did not complete')
        package = folder / entry['package']
        require(sha(package) == entry['sha256'], model + ': uploaded ZIP hash differs')
        with zipfile.ZipFile(package) as archive:
            for member in ['predict.py', 'model.json']:
                digest = hashlib.sha256(archive.read(member)).hexdigest()
                require(digest == entry['local_member_sha256'][member]
                        and digest.startswith(entry['server_member_sha256_prefixes'][member]),
                        model + ': server member fingerprint differs')
        metrics[model] = {name: float(value) for name, value in entry['public_metrics'].items()}
        require(all(np.isfinite(value) for value in metrics[model].values()),
                model + ': invalid public metric')

    _, logistic = count_solutions(rows, metrics['logistic'])
    require(len(logistic) == 1, 'Original logistic confusion counts are ambiguous')
    tp, fp, fn, tn = logistic[0]
    positive = tp + fn
    negative = fp + tn
    require(positive == record['public_positive_count'], 'Public positive denominator differs')
    forest = metrics['forest']
    require(all(forest[name] == 0 for name in ['precision', 'recall', 'f1']),
            'Forest count derivation requires zero displayed precision, recall and F1')
    # Any true positive on 302 rows would produce nonzero four-decimal recall.
    forest_counts = [[0, alerts, positive, negative - alerts]
                     for alerts in range(negative + 1)
                     if abs(.5 * (negative - alerts) / negative - forest['balanced_accuracy']) < .00005]
    require(len(forest_counts) == 1, 'Original forest confusion counts are ambiguous')
    for model, counts in [('logistic', logistic[0]), ('forest', forest_counts[0])]:
        require(dict(zip(['tp', 'fp', 'fn', 'tn'], counts)) == by_model[model]['derived_confusion_counts'],
                model + ': saved confusion counts differ from displayed metrics')
    return record


def run(project=PROJECT, packages=True):
    """Return engineering evidence, the next evaluation step and documented limits."""
    project = Path(project).resolve()
    # Read the existing participant-attested record instead of repeating an
    # obsolete claim that another collaboration/judgment is still required.
    joint_path = project / 'revision_20261117/content_revision_20261118/joint_extension_judgment_20261203.json'
    joint = json.loads(joint_path.read_text()) if joint_path.is_file() else {}
    joint_confirmed = joint.get('status') == 'JOINT_RECOMMENDATION_CONFIRMED_BY_USER'
    train = pd.read_csv(project / 'Account_CS_data/train.csv', dtype={'CIK': 'string'})
    validation = pd.read_csv(project / 'Account_CS_data/validation.csv', dtype={'CIK': 'string'})
    require(not (set(train.CIK) & set(validation.CIK)), 'Company overlap across splits')
    require(not (set(train.observation_id) & set(validation.observation_id)),
            'Observation IDs overlap across splits')
    for frame in [train, validation]:
        require(not frame.duplicated(['CIK', 'fiscal_year']).any(), 'Duplicate firm-years')
        require(frame.observation_id.is_unique, 'Duplicate observation IDs')
    evidence = {'scope': 'Engineering verification of saved work; no model fitting',
                'train_rows': len(train), 'validation_rows': len(validation),
                'firm_overlap': 0, 'validation_metrics': verify_validation(project),
                'releases': {name: verify_release(project, release, submission)
                             for name, release, submission in RELEASES},
                'rubric_inventory': verify_requirement_map(project),
                'blind_population': verify_blind_population(project, set(train.observation_id) | set(validation.observation_id)),
                'reporting_release_policy': json.loads((project / 'continuation_config.json').read_text()).get('reporting_release_policy', {}),
                'blind_inputs_or_outcomes_opened': False,
                'milestones_all_complete': False,
                'next_evaluation_step': 'Both original models have aggregate public results. Aligned outcomes would evaluate the 339 project-cutoff decisions and individual blind errors.',
                'aggregate_public_reveal': verify_aggregate_reveal(project),
                'frozen_adapter_readiness': verify_frozen_adapter_readiness(project),
                'original_public_evaluation': verify_original_public_evaluation(project),
                'joint_extension_recommendation': {
                    'participant_confirmed': joint_confirmed,
                    'confirmation_date': joint.get('confirmation_date'),
                    'recommendation': joint.get('recommendation'),
                    'scope': 'Existing team recommendation; no additional collaboration event is imposed'},
                'presentation': verify_presentation(project, required=packages),
                'case_assignments': verify_case_assignments(project),
                'competition_status': verify_competition_record(project),
                'vm_research': verify_vm_inventory(project),
                'parameter_tuning_C': verify_parameter_tuning(project),
                'challenger_search_150': verify_challenger_search(project),
                'documented_limits_and_team_tasks': [
                               'Original release designated primary reporting comparison; capacity revision remains secondary sensitivity',
                               ('Full extension benchmark/metric reading; joint recommendation already participant-confirmed'
                                if joint_confirmed else 'Full extension benchmark/metric reading; joint recommendation not found in this copy'),
                               'Unresolved source definitions and historical availability',
                               'Substantive joint defense; preparation is not the event']}
    if packages:
        evidence['packages'] = check_packages(project)
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--skip-packages', action='store_true',
                        help='Check saved research evidence before rebuilding export archives')
    args = parser.parse_args()
    print(json.dumps(run(args.project, packages=not args.skip_packages), indent=2))
