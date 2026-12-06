"""Run the five saved-evidence notebook cells without a network kernel.

The isolated IPython namespace executes the original cell text. Captured outputs
come from this actual execution; no saved numerical output is invented or copied.
"""
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
p=Path('write_up/Milestone_7_Integrated_Defense.ipynb');b=nbformat.read(p,4)
shell=InteractiveShell.instance();count=0
for c in b.cells:
 if c.cell_type!='code':continue
 count+=1
 with capture_output() as output:
  result=shell.run_cell(c.source,store_history=False)
 if result.error_before_exec or result.error_in_exec:raise RuntimeError(str(result.error_before_exec or result.error_in_exec))
 outputs=[]
 if output.stdout:outputs.append(nbformat.v4.new_output('stream',name='stdout',text=output.stdout))
 if output.stderr:outputs.append(nbformat.v4.new_output('stream',name='stderr',text=output.stderr))
 for rich in output.outputs:outputs.append(nbformat.v4.new_output('display_data',data=rich.data,metadata=rich.metadata))
 c.outputs=outputs;c.execution_count=count
nbformat.validate(b);nbformat.write(b,p)
print('Executed',count,'original saved-evidence cells in an isolated IPython namespace.')
