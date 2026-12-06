"""Portable diversified-model scoring. Never fits, reads labels, or ranks a test batch.

Rank blends use references saved from the fitting sample. Consequently one row's
score is unchanged if other test rows are added, reordered or removed. These
ranking scores are not claimed to be calibrated probabilities.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
import native_predict as native
import legacy_predict as legacy

def transform(records,p):
 if p['mode']!='peer_year':return native.transform(records,p)
 x=native.matrix(records,p['fields']);missing=np.isnan(x)
 for j in range(x.shape[1]):
  for i,row in enumerate(records):
   if missing[i,j]:continue
   industry=str(row.get('industry',''));year=str(row.get('fiscal_year',''))
   reference=p['peer'].get(industry+'|'+year,p['peer'].get(industry,p['global']))
   x[i,j]=native.ecdf(x[i:i+1,j],reference[j] or p['global'][j])[0]
 return np.concatenate([x,missing.astype(float)],axis=1) if p['indicators'] else x

def member_scores(records,m):
 if m['schema']=='cs330_cloud_parameters_v1':return legacy.probabilities(records,m)
 if m['schema']=='rbf_svm_rank_v1':
  x=legacy.input_matrix(records,m['features']);p=m['preprocessing'];missing=np.isnan(x)
  x=np.clip(x,p['lower'],p['upper']);x=np.where(missing,p['median'],x)
  x=np.concatenate([x,missing[:,p['indicators']].astype(float)],axis=1)
  x=(x-p['mean'])/p['scale'];support=np.asarray(m['support'])
  squared=np.maximum(0,np.sum(x*x,axis=1)[:,None]+np.sum(support*support,axis=1)[None,:]-2*x@support.T)
  raw=np.exp(-m['gamma']*squared)@np.asarray(m['dual'])+m['intercept']
  return 1/(1+np.exp(-np.clip(raw,-700,700)))
 if m['schema']=='cs330_native_hgb_v1' and m['transform']['mode']!='peer_year':return native.probabilities(records,m)
 if m['schema']!='cs330_native_hgb_v1':raise ValueError('Unknown member schema')
 # Same HGB traversal, with the training-only industry/year transform.
 x=transform(records,m['transform']);raw=np.full(len(x),m['intercept'])
 for t in m['trees']:
  node=np.zeros(len(x),dtype=int);leaf=np.asarray(t['leaf'],bool);left=np.asarray(t['left']);right=np.asarray(t['right'])
  for _ in range(len(left)):
   active=np.flatnonzero(~leaf[node])
   if not len(active):break
   n=node[active];values=x[active,np.asarray(t['feature'])[n]]
   go=np.where(np.isnan(values),np.asarray(t['missing_left'],bool)[n],values<=np.asarray(t['threshold'])[n])
   node[active]=np.where(go,left[n],right[n])
  else:raise ValueError('Cyclic tree')
  raw+=np.asarray(t['value'])[node]
 return 1/(1+np.exp(-np.clip(raw,-700,700)))

def arm_scores(records,arm):
 return np.mean([member_scores(records,m) for m in arm['members']],axis=0)

def probabilities(records,m):
 if m['schema']!='cs330_diverse_bundle_v1':raise ValueError('Unknown bundle schema')
 values=[]
 for component in m['components']:
  v=arm_scores(records,component['arm'])
  if m['aggregation']=='fixed_reference_rank':v=native.ecdf(v,component['reference'])
  values.append(v*component['weight'])
 result=np.sum(values,axis=0)
 if not np.isfinite(result).all() or not ((result>=0)&(result<=1)).all():raise ValueError('Invalid scores')
 return result

def run(inp,model,out):
 m=json.loads(Path(model).read_text())
 with open(inp,newline='') as stream:
  reader=csv.DictReader(stream);fields=reader.fieldnames or [];rows=list(reader)
  if len(fields)!=len(set(fields)):raise ValueError('Duplicate columns')
 required={'observation_id'}
 for component in m['components']:
  for member in component['arm']['members']:
   if member['schema']=='cs330_native_hgb_v1':
    required.update(member['transform']['fields'])
    if member['transform']['mode'] in ['peer','peer_year']:required.add('industry')
    if member['transform']['mode']=='peer_year':required.add('fiscal_year')
   else:
    for name in member['features']:required.update(legacy.RATIOS[name] if name in legacy.RATIOS else legacy.BASE if name=='missing_count_new' else [name])
 if not required.issubset(fields):raise ValueError('Missing input fields: '+str(required-set(fields)))
 ids=[r['observation_id'] for r in rows]
 if len(set(ids))!=len(ids) or any(not value.strip() for value in ids):raise ValueError('Invalid IDs')
 result=probabilities(rows,m)
 with open(out,'w',newline='') as stream:
  writer=csv.writer(stream);writer.writerow(['observation_id','predicted_probability']);writer.writerows(zip(ids,result))
 return len(rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(run(a.input,a.model,a.output))
