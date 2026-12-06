"""Legacy read-only release health check with explicit project-pair scope.

Usage: python3 completion_m4_m7/project_status.py --project .
Library: from project_status import inspect_project

Only named manifests, code and prediction artifacts are read. This checker never
opens blind feature data, fits models, submits files or invents missing outcomes.
For current package-wide verification use reproducibility/verify_saved_work.py.
The current criterion ledger takes precedence over the legacy CS-only record.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    """A content hash detects changed files even when their filenames stay the same."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_project(project, package=None):
    """Return evidence and remaining work as plain data; do not write any files.

    project: folder containing risk_workflow.py and Account_CS_data/.
    package: optional location of the additive package (useful before installation).
    A missing artifact means 'not evidenced', rather than proof it never existed.
    """
    project = Path(project).expanduser().resolve()
    package = Path(package).expanduser().resolve() if package else project/'completion_m4_m7'
    errors, checks = [], []
    if not (project/'risk_workflow.py').is_file():
        return {'status':'INVALID_PROJECT_PATH','project':str(project),
                'errors':['Expected risk_workflow.py at the selected project root']}
    state = dict(project=str(project),package=str(package),checks=checks,errors=errors,
        collaboration='Complete per user confirmation on November 17, 2026; no additional meetings inferred.',
        genuine_blind_performance='NOT_EVIDENCED',external_submission='NOT_EVIDENCED',
        final_defense='NOT_EVIDENCED',blind_observations_read_by_checker=False,
        external_submission_scope='Preserved 339-row project pair only; separate A22/B29 competition receipts are outside this checker')
    lock_path = package/'snapshot_release_v2/snapshot_lock.json'
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        for name, expected in lock['file_hashes'].items():
            path = lock_path.parent/name
            if not path.is_file() or digest(path)!=expected:
                errors.append('Locked artifact missing/changed: '+name)
        checks.append('Snapshot artifact lock inspected')
        state['snapshot_lock'] = lock['state']
        state['design'] = lock['design']
    else:
        errors.append('Snapshot artifact lock not found')
    receipt_path = package/'blind_submission/prediction_receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        prediction_path = receipt_path.parent/'predictions.csv'
        if not prediction_path.is_file() or digest(prediction_path)!=receipt['predictions_sha256']:
            errors.append('Blind predictions missing or changed')
        if not lock_path.exists() or digest(lock_path)!=receipt['snapshot_lock_sha256']:
            errors.append('Prediction receipt does not match snapshot lock')
        state['blind_prediction_rows'] = receipt['rows']
        state['blind_prediction_created_utc'] = receipt['created_utc']
        state['blind_prediction_status'] = receipt['status']
        state['company_id_available'] = receipt['company_id_available']
        checks.append('Preserved prediction hash and associated lock inspected')
    else:
        errors.append('Preserved blind prediction receipt not found')
    # Submission is a human/external event. A local prediction is not its receipt.
    submission_receipt = package/'blind_submission/external_submission_receipt.json'
    if submission_receipt.exists():
        external = json.loads(submission_receipt.read_text())
        if all(external.get(k) for k in ['submitted_at','channel','evidence_reference','predictions_sha256']):
            if receipt_path.exists() and external['predictions_sha256']==receipt['predictions_sha256']:
                state['external_submission']='RECORDED_EXTERNAL_RECEIPT; independently verify referenced evidence'
            else:
                errors.append('External receipt prediction hash mismatch')
        else:
            errors.append('External submission receipt is incomplete')
    reveal_path = package/'blind_reveal/reveal_receipt.json'
    if reveal_path.exists():
        reveal = json.loads(reveal_path.read_text())
        if receipt_path.exists() and reveal['prediction_sha256']==receipt['predictions_sha256']:
            required = ['blind_metrics.csv','blind_case_review.csv']
            if all((reveal_path.parent/name).is_file() for name in required):
                state['genuine_blind_performance']='REVEAL_OUTPUTS_PRESENT; verify label provenance and actual accounting explanations'
        else:
            errors.append('Reveal receipt prediction hash mismatch')
    # A successful prediction lock does not complete research or source verification.
    # Read the evidence map so callers see those open items as well as M6/M7.
    canonical_rubric = project/'reproducibility/Handout_72_Criterion_Evidence.csv'
    rubric_path = canonical_rubric if canonical_rubric.is_file() else package/'handout_rubric_evidence.csv'
    state['rubric_source'] = str(rubric_path)
    state['rubric_scope'] = 'Coverage within documented limits; not a grade or exhaustive completion audit'
    state['rubric_open_items'] = []
    if rubric_path.exists():
        with rubric_path.open(encoding='utf-8-sig', newline='') as handle:
            for item in csv.DictReader(handle):
                status = item.get('status','').strip()
                # The earlier CS-only file used free-text status phrases.
                # Keep that historical filter when the canonical ledger is absent.
                needs_review = (status not in {'EVIDENCED','DONE','COMPLETE','VERIFIED'}
                                if canonical_rubric.is_file() else
                                any(word in status.upper() for word in ['PARTIAL','PENDING','DRAFT','PROPOSED']))
                if needs_review:
                    state['rubric_open_items'].append({
                        'criterion_id':item.get('criterion_id',''), 'course':item.get('course',''),
                        'CS_criterion':item.get('requirement',item.get('CS_criterion','')),
                        'status':status,
                        'remaining':item.get('limitations_or_remaining',item.get('remaining','')),
                        'evidence_scope':item.get('evidence_scope','')})
    state['remaining'] = []
    state['handoff_notes'] = []
    if state['external_submission']=='NOT_EVIDENCED':
        state['handoff_notes'].append('No external receipt for the preserved project pair is recorded. Follow any actual course transmission directions; competition upload is not an additional handout deliverable.')
    if state['genuine_blind_performance']=='NOT_EVIDENCED':
        state['remaining'].append('Obtain genuine reveal labels; run locked reveal; explain actual blind TP/TN/FP/FN.')
    state['remaining'].append('Finalize the report/deck with genuine blind findings and perform the actual defense.')
    state['status'] = 'EVIDENCE_ERROR' if errors else 'PREDICTIONS_PRESERVED_FINAL_EVENTS_PENDING'
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--package',type=Path)
    args=parser.parse_args()
    state=inspect_project(args.project,args.package)
    print(json.dumps(state,indent=2))
    # Pending events are not software errors. A changed model/prediction is.
    return 1 if state['status'] in ['EVIDENCE_ERROR','INVALID_PROJECT_PATH'] else 0


if __name__=='__main__':
    raise SystemExit(main())
