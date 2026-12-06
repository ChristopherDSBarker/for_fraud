"""Portable native-NaN HGB inference; no sklearn, fitting, labels or network."""
import argparse,csv,json
from pathlib import Path
import numpy as np
BASE=['accounts_receivable','asset_growth','roa','accruals']
RATIOS={'soft_assets_new':('soft',None),'receivables_inventory_change_new':('changes',None)}
def number(row,name):
 try:x=float(row.get(name,''))
 except (ValueError,TypeError):return np.nan
 return x if np.isfinite(x) else np.nan

def matrix(records,fields):
 rows=[]
 for r in records:
  vals=[]
  for f in fields:
   if f=='soft_assets_new':
    total,cash,ppe=[number(r,c) for c in ['total_assets','cash','property_plant_equipment']]
    v=(total-cash-ppe)/total if total>0 else np.nan
   elif f=='receivables_inventory_change_new':
    a,b=number(r,'receivables_growth'),number(r,'inventory_growth');v=(a+b)/2
   else:v=number(r,f)
   vals.append(v if np.isfinite(v) else np.nan)
  rows.append(vals)
 return np.asarray(rows,dtype=float).reshape(len(records),len(fields))

def ecdf(values,reference):
 ref=np.asarray(reference,dtype=float)
 return (np.searchsorted(ref,values,side='left')+np.searchsorted(ref,values,side='right'))/(2*max(1,len(ref)))

def transform(records,p):
 x=matrix(records,p['fields']);missing=np.isnan(x)
 if p['mode'] in ['peer','quantile']:
  for j in range(x.shape[1]):
   for i,r in enumerate(records):
    if missing[i,j]:continue
    key=str(r.get('industry',''))
    refs=p['peer'].get(key,p['global']) if p['mode']=='peer' else p['global']
    ref=refs[j] or p['global'][j]
    x[i,j]=ecdf(x[i,j],ref)
 if p['indicators']:x=np.concatenate([x,missing.astype(float)],axis=1)
 return x

def probabilities(records,m):
 if m['schema']!='cs330_native_hgb_v1':raise ValueError('Unknown model schema')
 x=transform(records,m['transform']);raw=np.full(len(x),m['intercept'])
 for t in m['trees']:
  node=np.zeros(len(x),dtype=int)
  leaf=np.asarray(t['leaf'],bool);left=np.asarray(t['left']);right=np.asarray(t['right'])
  for _ in range(len(left)):
   active=np.flatnonzero(~leaf[node])
   if not len(active):break
   n=node[active];value=x[active,np.asarray(t['feature'])[n]]
   go=np.where(np.isnan(value),np.asarray(t['missing_left'],bool)[n],value<=np.asarray(t['threshold'])[n])
   node[active]=np.where(go,left[n],right[n])
  else:raise ValueError('Cyclic tree')
  raw+=np.asarray(t['value'])[node]
 result=1/(1+np.exp(-np.clip(raw,-700,700)))
 if not np.isfinite(result).all():raise ValueError('Nonfinite scores')
 return result

def run(inp,model,out):
 m=json.loads(Path(model).read_text())
 with open(inp,newline='') as f:
  reader=csv.DictReader(f);cols=reader.fieldnames or []
  if len(cols)!=len(set(cols)):raise ValueError('Duplicate columns')
  required=set(m['transform']['fields'])|{'observation_id'}
  if m['transform']['mode']=='peer':required.add('industry')
  if not required.issubset(cols):raise ValueError('Missing fields: '+str(required-set(cols)))
  rows=list(reader)
 ids=[r['observation_id'] for r in rows]
 if any(not x.strip() for x in ids) or len(ids)!=len(set(ids)):raise ValueError('Invalid IDs')
 scores=probabilities(rows,m)
 with open(out,'w',newline='') as f:
  w=csv.writer(f);w.writerow(['observation_id','predicted_probability']);w.writerows(zip(ids,scores))
 return len(rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(run(a.input,a.model,a.output))
