"""Local exploratory inference in the recorded native-library environment.

Outputs ranking_score, not an official competition probability submission. Uses
only saved transforms and estimators; never fits, looks up labels or ranks the
scored batch against itself. Load only this experiment's trusted joblib export.
"""
import argparse
from pathlib import Path
import joblib,numpy as np,pandas as pd
import run

def predict(frame,bundle,recipe):
 members=bundle['recipes'][recipe];values=[]
 for name in members:
  item=bundle['models'][name];raw=run.score(frame,item['model'])
  values.append(raw if len(members)==1 or recipe=='prob_bag' else run.ecdf(raw,item['reference']))
 result=np.mean(values,axis=0);assert np.isfinite(result).all();return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--recipe');a=p.parse_args();frame=pd.read_csv(a.input,dtype={'observation_id':str,'CIK':str});assert frame.observation_id.notna().all() and frame.observation_id.is_unique;bundle=joblib.load(a.model);recipe=a.recipe or bundle['selected_recipe'];out=pd.DataFrame({'observation_id':frame.observation_id,'ranking_score':predict(frame,bundle,recipe)});out.to_csv(a.output,index=False);print('Scored',len(out),'rows with',recipe,'without fitting')
