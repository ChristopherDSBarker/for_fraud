"""Execute only M7's saved-evidence displays. Its five cells never fit models."""
from pathlib import Path
import json,nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
P=Path(__file__).resolve().parents[2];root=P/'work/package_refresh_20261203/kernels';folder=root/'cs330-saved';folder.mkdir(parents=True,exist_ok=True)
(folder/'kernel.json').write_text(json.dumps({'argv':['/usr/bin/python3','-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'CS330 saved evidence','language':'python'}))
km=KernelManager(kernel_name='cs330-saved',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(root)]))
p=P/'write_up/Milestone_7_Integrated_Defense.ipynb';b=nbformat.read(p,4)
client=NotebookClient(b,km=km,timeout=120,resources={'metadata':{'path':str(P)}})
client.execute();nbformat.write(b,p);print('Executed five saved-evidence display/check cells; no training.')
