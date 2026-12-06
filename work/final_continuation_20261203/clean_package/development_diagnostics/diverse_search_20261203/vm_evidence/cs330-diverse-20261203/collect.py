"""After successful VM completion, record actual-runtime fold membership and archive.

The membership file is a deterministic reconstruction in the same sklearn runtime
and from the same hashed inputs/seeds, not a fabricated training log. It can be
checked against the execution's saved outer fold counts. No classifier is fitted.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,tarfile
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import sklearn

def collect(root):
 root=Path(root).absolute();out=root/'results';result=json.loads((out/'result.json').read_text());assert result['completed'];assert (out/'packages.json').is_file()
 protocol=json.loads((out/'protocol.json').read_text());frames=[]
 for name,digest in protocol['sources'].items():
  path=root/'data'/name;assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
  frames.append(pd.read_csv(path,dtype={'observation_id':str,'CIK':str}))
 data=pd.concat(frames,ignore_index=True);rows=[]
 for repeat,seed in enumerate(protocol['outer_seeds'],1):
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(data,data.AAER_related,data.CIK),1):
   assert not set(data.CIK.iloc[a])&set(data.CIK.iloc[b])
   rows.extend(dict(repeat=repeat,fold=fold,observation_id=data.observation_id.iloc[i],CIK=data.CIK.iloc[i]) for i in b)
 pd.DataFrame(rows).to_csv(out/'outer_fold_membership.csv',index=False)
 membership=dict(kind='Same-runtime deterministic reconstruction of the exact committed folds; compared with saved outer execution counts',sklearn=sklearn.__version__,model_fitting=False)
 (out/'membership_provenance.json').write_text(json.dumps(membership,indent=2)+'\n')
 files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='archive_inventory.json'}
 inventory=dict(collected_utc=datetime.now(timezone.utc).isoformat(),files=files,scope='Completed finite experiment, exact source and data, raw scores, portable candidates; no submissions')
 (root/'archive_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
 archive=root.parent/'CS330_Diverse_Results_20261203.tar.gz';assert not archive.exists(),'Preserve existing export'
 with tarfile.open(archive,'w:gz') as stream:
  for path in sorted(root.rglob('*')):
   if path.is_file() and '__pycache__' not in path.parts:stream.add(path,arcname=str(Path(root.name)/path.relative_to(root)),recursive=False)
 print(json.dumps(dict(result=result,archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),inventory_files=len(files)),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();collect(a.root)
