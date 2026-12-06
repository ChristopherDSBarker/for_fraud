"""Portable parameter inference. No fitting, labels, networking or sklearn imports."""
import argparse,csv,json
from pathlib import Path
import numpy as np
BASE=['accounts_receivable','asset_growth','roa','accruals']
RATIOS={'turnover_new':('revenue','total_assets'),'receivables_assets_new':('accounts_receivable','total_assets'),'cash_assets_new':('cash','total_assets'),'inventory_assets_new':('inventory','total_assets'),'margin_new':('gross_profit','revenue')}
def number(row,name):
 v=row.get(name,'')
 try:x=float(v)
 except (ValueError,TypeError):return np.nan
 return x if np.isfinite(x) else np.nan

def input_matrix(records,names):
 out=[]
 for r in records:
  vals=[]
  for name in names:
   if name in RATIOS:
    a,b=RATIOS[name];num,den=number(r,a),number(r,b)
    v=num/den if np.isfinite(num) and np.isfinite(den) and den>0 else np.nan
   elif name=='missing_count_new':v=sum(not np.isfinite(number(r,c)) for c in BASE)
   else:v=number(r,name)
   vals.append(v if np.isfinite(v) else np.nan)
  out.append(vals)
 return np.asarray(out,dtype=float).reshape(len(records),len(names))

def probabilities(records,m):
 if m['schema']!='cs330_cloud_parameters_v1':raise ValueError('Unknown schema')
 x=input_matrix(records,m['features']);p=m['preprocessing'];missing=np.isnan(x)
 x=np.clip(x,p['lower'],p['upper']);x=np.where(np.isnan(x),p['median'],x)
 x=np.concatenate([x,missing[:,p['indicators']].astype(float)],axis=1)
 x=(x-np.asarray(p['mean']))/np.asarray(p['scale'])
 def leaves(t,z):
  node=np.zeros(len(z),dtype=int)
  for _ in range(len(t['left'])):
   active=np.flatnonzero(~np.asarray(t['leaf'],dtype=bool)[node])
   if not len(active):return np.asarray(t['value'])[node]
   n=node[active];go=z[active,np.asarray(t['feature'])[n]]<=np.asarray(t['threshold'])[n]
   node[active]=np.where(go,np.asarray(t['left'])[n],np.asarray(t['right'])[n])
  raise ValueError('Cyclic tree')
 if m['kind'] in ['rf','extra']:
  x=x.astype(np.float32);score=sum(leaves(t,x) for t in m['trees'])/len(m['trees'])
 elif m['kind']=='boost':
  raw=np.full(len(x),m['intercept'])
  for t in m['trees']:raw+=leaves(t,x)
  score=1/(1+np.exp(-np.clip(raw,-700,700)))
 else:
  raw=x@np.asarray(m['coefficients'])+m['intercept'];score=1/(1+np.exp(-np.clip(raw,-700,700)))
 if not np.isfinite(score).all() or not ((score>=0)&(score<=1)).all():raise ValueError('Invalid probabilities')
 return score

def run(inp,model,out):
 m=json.loads(Path(model).read_text())
 with open(inp,newline='') as f:
  reader=csv.DictReader(f);fields=reader.fieldnames or []
  if len(fields)!=len(set(fields)):raise ValueError('Duplicate columns')
  required={'observation_id'}
  for c in m['features']:required.update(RATIOS[c] if c in RATIOS else BASE if c=='missing_count_new' else [c])
  if not required.issubset(fields):raise ValueError('Missing input fields')
  rows=list(reader)
 ids=[r['observation_id'] for r in rows]
 if len(ids)!=len(set(ids)) or any(not x.strip() for x in ids):raise ValueError('Invalid IDs')
 scores=probabilities(rows,m)
 with open(out,'w',newline='') as f:
  w=csv.writer(f);w.writerow(['observation_id','predicted_probability']);w.writerows(zip(ids,scores))
 return len(ids)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--input',required=True);a.add_argument('--model',required=True);a.add_argument('--output',required=True);v=a.parse_args();print('Rows:',run(v.input,v.model,v.output))
