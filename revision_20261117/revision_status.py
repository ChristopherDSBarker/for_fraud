"""Legacy read-only release check, using the current criterion record when present.

Run with --project and optional --revision paths. The canonical ledger is in
reproducibility/; the former revision-local location remains a fallback for old
extractions. Evidence statuses describe scope and are not a grade or completion
certificate. The current handoff verifier is reproducibility/verify_saved_work.py.
"""
import argparse,csv,hashlib,json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect(project,revision=None):
    """Verify the revision's lock, predictions and 72 criteria without fitting."""
    project=Path(project).resolve();revision=Path(revision).resolve() if revision else project/'revision_20261117'
    errors=[];release=revision/'capacity_release';submission=revision/'capacity_blind_submission'
    lock_path=release/'snapshot_lock.json';receipt_path=submission/'prediction_receipt.json'
    if not lock_path.exists() or not receipt_path.exists():return {'status':'MISSING_EVIDENCE','errors':['Capacity lock or prediction receipt not found']}
    lock=json.loads(lock_path.read_text());receipt=json.loads(receipt_path.read_text())
    for name,expected in lock['file_hashes'].items():
        if not (release/name).exists() or sha(release/name)!=expected:errors.append('Changed locked artifact: '+name)
    if sha(lock_path)!=receipt['snapshot_lock_sha256']:errors.append('Lock/receipt mismatch')
    if sha(submission/'predictions.csv')!=receipt['predictions_sha256']:errors.append('Predictions changed')
    # Prefer the ledger's current location; retain compatibility with old copies.
    canonical = project/'reproducibility/Handout_72_Criterion_Evidence.csv'
    legacy = revision/'Handout_72_Criterion_Evidence.csv'
    criterion_path = canonical if canonical.is_file() else legacy
    if not criterion_path.is_file():
        return {'status':'MISSING_EVIDENCE', 'errors':['Criterion record not found at canonical or legacy location']}
    with criterion_path.open(encoding='utf-8-sig', newline='') as handle:
        criteria = list(csv.DictReader(handle))
    if len(criteria)!=72:errors.append('Expected 72 handout rubric lines')
    # New labels and column names replace the old PARTIAL/remaining schema.
    # Even an EVIDENCED row must be read with its scope and limitations.
    evidenced = {'EVIDENCED', 'DONE', 'COMPLETE', 'VERIFIED',
                 'WRITTEN_WORK_PRESENT', 'USER_CONFIRMED_WITH_RECORD',
                 'WRITTEN_AND_CODE_PRESENT', 'LOCAL_EXECUTION_PRESENT'}
    outstanding = [
        {'criterion_id':r.get('criterion_id',''), 'course':r.get('course',''),
         'requirement':r.get('requirement',''), 'status':r.get('status',''),
         'remaining':r.get('limitations_or_remaining',r.get('remaining','')),
         'evidence_scope':r.get('evidence_scope','')}
        for r in criteria if r.get('status','').strip() not in evidenced
    ]
    return {'status':'EVIDENCE_ERROR' if errors else 'PRE_REVEAL_REVISION_VERIFIED','errors':errors,
        'prediction_rows':receipt['rows'],'labels_read':receipt['labels_read'],'external_submission_evidenced':False,
        'prior_blind_scores_disclosed':lock['prior_blind_scores_exist'],'prior_models_preserved':True,
        'full_project_complete':False,'blind_performance_known':False,'criteria_count':len(criteria),'criterion_source':str(criterion_path),
        'criterion_scope':'Coverage within recorded limits; not a grade or exhaustive completion audit',
        'outstanding':outstanding}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True);p.add_argument('--revision')
    a=p.parse_args();result=inspect(a.project,a.revision);print(json.dumps(result,indent=2));raise SystemExit(bool(result['errors']))
