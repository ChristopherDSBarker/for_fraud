"""Package seven milestones, their supporting overview and preserved support; never fit a model."""
import argparse,csv,hashlib,json,shutil,zipfile
from pathlib import Path
if __package__:
 from .handout_policy import HANDOUT_COPIES, handout_digest, is_handout_pdf
else:
 from handout_policy import HANDOUT_COPIES, handout_digest, is_handout_pdf
PROJECT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def refresh(preserve_final_exports=False):
 submission=PROJECT/'submission'
 source={'risk_workflow.py','test_risk_workflow.py','requirements-continuation.txt','continuation_config.json'}
 source.update(str(p.relative_to(PROJECT)) for p in (PROJECT/'write_up').glob('Milestone_*.ipynb'))
 source.add('write_up/milestone_all.ipynb')
 source.add('README.md')
 source.add('reference/CS330_Day23_Student_version_NN_Optimization_v10_Student.ipynb')
 source.add('competition_submission/top5_20261203/prepare_top5.py')
 # Ship the isolated challenger code and tests beside the canonical notebooks.
 challenger=PROJECT/'development_diagnostics/cloud_trials_20261203'
 source.update(str(p.relative_to(PROJECT)) for p in challenger.glob('*.py'))
 source.add('reproducibility/Feature_Missingness_Audit.json')
 for folder in ['reproducibility','revision_20261117']:
  source.update(str(p.relative_to(PROJECT)) for p in (PROJECT/folder).glob('*.py') if p.name!='revision_status.py')
 source.update(['revision_20261117/content_revision_20261118/render_report.py','reproducibility/requirements-diagnostics.txt','reproducibility/ARTIFACT_MAP.csv','reproducibility/Handout_72_Criterion_Evidence.csv','revision_20261117/requirements-modeling.txt'])
 supporting=set()
 latest=PROJECT/'competition_submission/top5_20261203'
 supporting.update(str(p.relative_to(PROJECT)) for p in latest.iterdir() if p.suffix in ['.zip','.json'])
 later=PROJECT/'competition_submission/dec4_20261204'
 if later.is_dir():
  supporting.update(str(p.relative_to(PROJECT)) for p in later.iterdir() if p.suffix in ['.zip','.json'])
 # Preserve the ranking-transfer experiment's status evidence and portable source.
 ranking=PROJECT/'development_diagnostics/ranking_transfer_20261203'
 source.update(str(p.relative_to(PROJECT)) for p in ranking.glob('*.py'))
 supporting.update(str(p.relative_to(PROJECT)) for p in ranking.iterdir()
                   if p.is_file() and p.suffix in ['.json','.txt','.zip'])

 # Original data and locked files support the notebooks; they add no requirements.
 for folder in ['reference','Account_CS_data','read-only','diagrams','artifacts','development_diagnostics/diagnosis_20261120','development_diagnostics/m5_regularization_20261201','development_diagnostics/cloud_trials_20261201','completion_m4_m7/development_evidence','completion_m4_m7/snapshot_release_v2','completion_m4_m7/blind_submission','revision_20261117/capacity_release','revision_20261117/capacity_blind_submission','revision_20261117/capacity_evidence','revision_20261117/development','revision_20261117/content_revision_20261118']:
  for p in (PROJECT/folder).rglob('*'):
   if p.is_file() and p.suffix in ['.csv','.json','.joblib','.pdf','.jpeg','.jpg','.png','.webp','.py','.txt'] and '__pycache__' not in p.parts and 'history' not in p.parts:
    supporting.add(str(p.relative_to(PROJECT)))
 supporting.update(str(p.relative_to(PROJECT)) for p in (PROJECT/'revision_20261117').glob('*.csv') if p.name!='Handout_72_Criterion_Evidence.csv')
 supporting.update(['competition_submission/Original_Forest_Submission.zip','competition_submission/Adapter_Verification.json','competition_submission/Original_Logistic_Submission.zip','competition_submission/Logistic_Adapter_Verification.json'])
 # Keep the supplied example's original instructions with its reference files.
 # This is preserved source material, not a generated working Markdown guide.
 supporting.add('read-only/example_submission/README.md')
 supporting.add('completion_m4_m7/current_verification.json')
 supporting.add('competition_submission/Frozen_Pair_Public_Evaluation.json')
 supporting.add('release_approvals.json')
 # Preserve the exact VM research inventory, including raw logs and historical
 # lab reports that the general evidence-extension filter intentionally omits.
 # The notebook verifies every member; omitting one breaks clean extraction.
 vm_record=PROJECT/'development_diagnostics/cloud_trials_20261201/evidence/execution_record.json'
 if vm_record.is_file():
  supporting.update(json.loads(vm_record.read_text()).get('remote_to_local',{}).values())
 # Include the complete isolated C run, including its raw log and candidate ZIP.
 c_record=PROJECT/'development_diagnostics/cloud_trials_20261201/parameter_tuning_C/transfer_record.json'
 if c_record.is_file():
  supporting.update(json.loads(c_record.read_text()).get('files',{}))
 # Every cited rubric source must survive a clean extraction of the report package.
 with (PROJECT/'reproducibility/Handout_72_Criterion_Evidence.csv').open(newline='') as stream:
  for row in csv.DictReader(stream):
   supporting.update(name.strip() for name in row['evidence_paths'].split(';'))
 # Include the exact downloaded December 3 evidence, including binary OOF
 # arrays, fold logs, executed source and the readable compressed score export.
 # Scratch UI captures and local dry runs are not final research evidence.
 for name in ['vm_metric_audit.json','all_150_trial_metrics.csv','execution_start.json','execution_result.json','protected_baseline.json','Experiment_Review.txt','Challenger_Source.zip','local_checks.json','verification_receipt.json','recomputed_metrics.csv','score_export_verification.json','all_oof_scores.csv.gz','download_receipt.json','CS330_Challenger_Results_20261203.tar.gz']:
  supporting.add(str((challenger/name).relative_to(PROJECT)))
 supporting.update(str(p.relative_to(PROJECT)) for p in (challenger/'vm_evidence').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 # Ship the research files in the historical inventory. Finder caches are
 # machine-local metadata and the verifier does not require them.
 supporting.update(name for name in json.loads((challenger/'protected_baseline.json').read_text())
                   if Path(name).name != '.DS_Store')
 supporting.add('write_up/Integrated_Project_Report.docx')
 # Include the completed diversified run without scratch renders or duplicate inputs.
 diverse=PROJECT/'development_diagnostics/diverse_search_20261203'
 source.update(str(p.relative_to(PROJECT)) for p in diverse.glob('*.py'))
 supporting.update(str(p.relative_to(PROJECT)) for p in diverse.glob('*') if p.is_file() and p.suffix in ['.json','.txt','.gz'])
 supporting.update(str(p.relative_to(PROJECT)) for p in (diverse/'vm_evidence').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 supporting.discard('revision_20261117/Extension_Claim_Verification.csv')
 supporting.discard('revision_20261117/content_revision_20261118/joint_extension_judgment_20261203.json')
 handout_references={name:handout_digest(PROJECT,name) for name in sorted(HANDOUT_COPIES)}
 if len(set(handout_references.values()))!=1:
  raise ValueError('Local copies of the handout have different fingerprints')
 source={name for name in source if not is_handout_pdf(name)}
 supporting={name for name in supporting if not is_handout_pdf(name)}
 supporting-=source
 members={'Source_Code.zip':source,'Supporting_Artifacts.zip':supporting}
 # Milestone refinement can refresh supporting snapshots while leaving the
 # existing report/deck untouched, as requested by the project participant.
 if not preserve_final_exports:
  for n in ['Integrated_Project_Report.pdf','Final_Presentation.pptx']:shutil.copy2(PROJECT/'write_up'/n,submission/n)
 for filename,names in members.items():
  temp=submission/(filename+'.tmp')
  with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
   for name in sorted(names):
    p=(PROJECT/name).resolve()
    if PROJECT not in p.parents or not p.is_file():raise ValueError('Invalid package input: '+name)
    z.write(p,name)
  temp.replace(submission/filename)
 manifest={'scope':'Integrated report and 28-slide defense, seven milestone notebooks, overview, December 1/3 VM evidence and five completed December 3 competition evaluations with construction comparison; December 4 original-pair public receipts; frozen releases preserved','requirements_authority':'reference/CS_Accounting_Project_Handoutv2.pdf','requirements_sha256':handout_references['reference/CS_Accounting_Project_Handoutv2.pdf'],'canonical_notebooks':sorted(n for n in source if n.endswith('.ipynb') and Path(n).name.startswith('Milestone_')),'supporting_overviews':['write_up/milestone_all.ipynb'],'final_deliverables':['Integrated_Project_Report.pdf','Final_Presentation.pptx'],'package_sha256':{n:sha(submission/n) for n in ['Integrated_Project_Report.pdf','Final_Presentation.pptx','Source_Code.zip','Supporting_Artifacts.zip']},'package_roles':{'Source_Code.zip':'Notebooks, executable source, tests and environment/configuration files','Supporting_Artifacts.zip':'Data, references, team records, saved evidence, frozen releases and predictions; extract both archives together'},'archive_members':{f:{n:sha(PROJECT/n) for n in sorted(ns)} for f,ns in members.items()},'reporting_release_policy':json.loads((PROJECT/'continuation_config.json').read_text()).get('reporting_release_policy',{}),'auxiliary_exports':{n:sha(PROJECT/n) for n in ['competition_submission/Original_Forest_Submission.zip','competition_submission/Adapter_Verification.json'] if (PROJECT/n).is_file()},'blind_performance_known':False,'aggregate_competition_performance_known':True,'aggregate_reveal_scope':'Both original models and separate P5_10 scored on 302 public rows; no aligned labels for the 339 project-cutoff decisions','diagnostics_are_frozen_submission':False}
 manifest['external_references']=handout_references
 (submission/'Repository_Manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('Packaged seven milestones, the supporting overview and preserved evidence, including the original example instructions; no working Markdown guides or history shipped.')
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--preserve-final-exports',action='store_true',
                     help='Refresh supporting packages without copying or regenerating the report/deck')
 refresh(preserve_final_exports=parser.parse_args().preserve_final_exports)
