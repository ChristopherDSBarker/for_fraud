"""Collect completed VM evidence and check reusable estimators, without fitting."""
from pathlib import Path
import json,hashlib,tarfile,joblib,subprocess,sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
import run,predict
r=ROOT/'results';result=json.loads((r/'result.json').read_text());assert result['completed']
f=pd.concat([pd.read_csv(ROOT/'data'/n,dtype={'CIK':str,'observation_id':str}) for n in ['train.csv','validation.csv']],ignore_index=True);bundle=joblib.load(r/'exploratory_models.joblib');checks=[]
for name,item in bundle['models'].items():
 raw=run.score(f,item['model']);np.testing.assert_allclose(np.sort(raw),item['reference'],rtol=0,atol=1e-12)
for recipe in bundle['recipes']:
 scores=predict.predict(f,bundle,recipe);np.testing.assert_allclose(predict.predict(f.iloc[:1],bundle,recipe)[0],scores[0],rtol=0,atol=1e-12);checks.append(dict(recipe=recipe,rows=len(f),batch_independent=True,finite=bool(np.isfinite(scores).all())))
 subprocess.run([sys.executable,'-B',str(ROOT/'predict.py'),'--input',str(ROOT/'data/validation.csv'),'--model',str(r/'exploratory_models.joblib'),'--recipe',recipe,'--output',str(r/f'interface_{recipe}.csv')],check=True)
(r/'model_checks.json').write_text(json.dumps(dict(passed=True,checks=checks,models_refitted=False,scope='Estimator serialization and batch invariance, not held-out performance'),indent=2)+'\n')
subprocess.run([sys.executable,'-m','pip','freeze'],check=True,stdout=(ROOT/'requirements-executed.txt').open('w'))
files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*') if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p.name!='archive_inventory.json'}
(ROOT/'archive_inventory.json').write_text(json.dumps(files,indent=2)+'\n')
archive=ROOT.parent/'CS330_Ranking_Transfer_20261203.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for name in sorted(files):t.add(ROOT/name,arcname=ROOT.name+'/'+name,recursive=False)
 t.add(ROOT/'archive_inventory.json',arcname=ROOT.name+'/archive_inventory.json',recursive=False)
print(json.dumps(dict(archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size,files=len(files),model_checks=checks),indent=2))
