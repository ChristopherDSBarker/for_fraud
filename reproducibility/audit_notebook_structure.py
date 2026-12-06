"""Verify notebook traceability and execution; do not infer academic completion."""
import ast,hashlib,json
from pathlib import Path
import nbformat
if __package__:
 from .handout_policy import HANDOUT_COPIES, handout_digest
else:
 from handout_policy import HANDOUT_COPIES, handout_digest
PROJECT=Path(__file__).resolve().parents[1]
def inspect(project=PROJECT,executed=False):
 project=Path(project)
 expected=handout_digest(project)
 files=sorted(p for p in (project/'write_up').glob('*.ipynb') if p.name.startswith('Milestone_'))
 if len(files)!=7:raise ValueError('Expected exactly seven canonical milestone notebooks')
 rows=[]
 overview=project/'write_up/milestone_all.ipynb'
 if overview.is_file():
  index=nbformat.read(overview,4);nbformat.validate(index)
  if index.metadata.notebook_role!='index_and_tldr_not_an_additional_milestone_or_final_deliverable':raise ValueError('Overview role is not explicit')
  for name,expected_hash in index.metadata.saved_source_hashes.items():
   actual=handout_digest(project,name) if name in HANDOUT_COPIES else hashlib.sha256((project/name).read_bytes()).hexdigest()
   if actual!=expected_hash:raise ValueError('Overview saved source changed: '+name)
  plots=0
  for cell in index.cells:
   if cell.cell_type!='code':continue
   if executed and cell.execution_count is None:raise ValueError('Overview has unexecuted code')
   for output in cell.get('outputs',[]):
    if output.output_type=='error':raise ValueError('Overview has a saved error')
    plots+=int('image/png' in output.get('data',{}))
  if executed and plots<2:raise ValueError('Overview charts are not embedded')
 for path in files:
  book=nbformat.read(path,4);nbformat.validate(book);trace=book.metadata.faculty_requirements
  if trace.handout_sha256!=expected or not trace.pages or not trace.requirements:raise ValueError('Missing PDF trace: '+path.name)
  images=code=0
  for cell in book.cells:
   if cell.cell_type!='code':continue
   code+=1
   # Inspect executable reads; displayed source-code strings are not executed.
   for node in ast.walk(ast.parse(cell.source)):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ['read_text','open']:
     if any(isinstance(x,ast.Constant) and isinstance(x.value,str) and x.value.endswith('.md') for x in ast.walk(node.func.value)):raise ValueError('External Markdown dependency: '+path.name)
   if executed and cell.execution_count is None:raise ValueError('Unexecuted cell: '+path.name)
   for output in cell.get('outputs',[]):
    if output.output_type=='error':raise ValueError('Saved error: '+path.name)
    images+=sum(k.startswith('image/') for k in output.get('data',{}))
  # Tables and figures both provide saved evidence; a graph is not required in every milestone.
  if executed and not images and not any(o.output_type=='display_data' for c in book.cells for o in c.get('outputs',[])):raise ValueError('Missing saved evidence display: '+path.name)
  rows.append({'milestone':trace.milestone,'notebook':path.name,'code_cells':code,'embedded_images':images,'handout_pages':list(trace.pages)})
 if sorted(x['milestone'] for x in rows)!=list(range(1,8)):raise ValueError('Milestone numbering differs')
 return rows
if __name__=='__main__':print(json.dumps(inspect(executed=True),indent=2))
