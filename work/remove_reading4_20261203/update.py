from pathlib import Path
import json,re,shutil,csv
P=Path.cwd();W=P/'work/remove_reading4_20261203'
pattern=re.compile(r'Ergun|Sefer|DeepFraud|10\.1002/isaf\.70021',re.I)
notes4='The project retains its numerical comparison because the preserved logistic and forest models already support a controlled study of ranking, review workload and accounting interpretation. Both use the same four named financial fields and company-separated validation. We therefore base the conclusion on the verified structured-data experiments and their limitations. This keeps the defense tied to work that can be inspected and reproduced.'
for p in (P/'write_up').glob('*.ipynb'):
 shutil.copy2(p,W/'before'/p.name);n=json.loads(p.read_text());cells=[]
 for c in n['cells']:
  if c['cell_type']!='markdown':cells.append(c);continue
  s=''.join(c['source'])
  if s.startswith('## Shared extension reading'):continue
  if c['metadata'].get('report_kind')=='paragraph' and pattern.search(s):continue
  s=s.replace('#### Shared narrative extension and team recommendation','#### Numerical model decision').replace('## M5 — Models, validation and shared extension','## M5 — Models and validation')
  if s.startswith('## Defense preparation: complete speaking script'):
   s=re.sub(r'### Slide 4:[^\n]*\n\n.*?(?=\n### Slide |\n## |\Z)','### Slide 4: Verified numerical model decision\n\n'+notes4+'\n',s,flags=re.S)
  # Remove unavailable-paper paragraphs, references and derived reading claims.
  blocks=re.split(r'\n\s*\n',s);kept=[]
  for block in blocks:
   if pattern.search(block):
    if block.startswith('|'):
     block='\n'.join(line for line in block.splitlines() if not pattern.search(line))
    elif block.startswith('## Source references'):
     block='\n'.join(line for line in block.splitlines() if not pattern.search(line))
    else:
     # Preserve unrelated sentences in mixed paragraphs, with no paper claims.
     block=' '.join(x for x in re.split(r'(?<=[.!?])\s+',block) if not pattern.search(x))
   if block.strip():kept.append(block)
  s='\n\n'.join(kept)
  s=s.replace('The team will retain the current numerical models and treat narrative/LLM analysis as future work.','The project retains the current numerical models.').replace('On December 3, the participant confirmed this joint recommendation.','The verified models and their preserved predictions remain the basis of the study.').replace('This choice does not demonstrate that text is scientifically inferior.','').replace('Narrative inputs may add operating context, while historical alignment, fixed representations and enforcement-label uncertainty require separate evaluation.','').replace('The original decision date and individual participants were unspecified, and an LLM implementation is not required.','')
  if s.strip():c['source']=s.splitlines(True);cells.append(c)
 n['cells']=cells;p.write_text(json.dumps(n,indent=2,ensure_ascii=False)+'\n')
p=P/'README.md';s=p.read_text();s=re.sub(r'## Required reading and source provenance\n.*?(?=\n## |\Z)','## Source provenance\n\nThe faculty handout governs requirements. The read-only/ folder preserves collaboration work. Reading briefs and synthesis are derived analysis and must rely on available source material. The unavailable fourth-reading analysis has been removed at the user’s request.\n',s,flags=re.S)
s='\n\n'.join(' '.join(x for x in re.split(r'(?<=[.!?])\s+',b) if not pattern.search(x)) if pattern.search(b) else b for b in s.split('\n\n'));p.write_text(s+'\n')
p=P/'reproducibility/Ergun_Sefer_Source_Status.json';shutil.copy2(p,W/'before'/p.name);p.write_text(json.dumps({'status':'REMOVED_FROM_CURRENT_ANALYSIS_AT_USER_REQUEST','full_paper_material_available':False,'full_paper_findings_claimed':False,'policy':'No abstract-based reading analysis or benchmark claims retained in current narrative. Faculty handout and preserved collaboration sources remain unchanged.'},indent=2)+'\n')
p=P/'reproducibility/Handout_72_Criterion_Evidence.csv';rows=list(csv.DictReader(p.open()));fields=list(rows[0]);r=next(x for x in rows if x['criterion_id']=='R04');r.update(status='NOT CLAIMED — not established',evidence_scope='Unavailable reading excluded from current analysis at user request',evidence_paths='reproducibility/Ergun_Sefer_Source_Status.json',evidence_location='Source exclusion record only',limitations_or_remaining='No reading completion, paper findings, benchmarks or faculty waiver claimed. The faculty requirement itself is not edited.')
with p.open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
(W/'notes4.json').write_text(json.dumps({'notes':notes4}))
