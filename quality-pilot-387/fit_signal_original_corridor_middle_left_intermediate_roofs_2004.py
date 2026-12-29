"""Triangulate explicitly marked static roof corners across wide training views.
Avoid repeated-window false feature tracks; one-view-at-a-time refits quantify
uncertainty for each actual landmark. 3D coordinates stay in private outputs.
"""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.loads((R/'original-corridor-middle-left-wide-native-train-cameras-private.json').read_text())};M=json.loads((R/'original-corridor-middle-left-intermediate-roof-marks-private.json').read_text());B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);out=[]
def cam(row,pixel):
 q=C[row];assert q['part']=='train';o=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);d=np.r_[(np.asarray(pixel)-q['principal'])/q['focalPx'],1.]@A@B.T;d/=np.linalg.norm(d);return o,d

def proj(v,row):
 q=C[row];o=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);d=(v-o)@B@A.T;return np.asarray(q['principal'])+q['focalPx']*d[:2]/d[2]

def fit(obs):
 a=np.array([cam(q['row'],q['pixel'])[0]for q in obs]);d=np.array([cam(q['row'],q['pixel'])[1]for q in obs]);A=np.eye(3)[None]-d[:,:,None]*d[:,None,:];x=np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,a));res=lambda v:np.concatenate([proj(v,q['row'])-q['pixel'] for q in obs]);return least_squares(res,x,loss='soft_l1',f_scale=2.).x
for k,obs in M.items():
 assert len(obs)>=5 and len({o['row']for o in obs})==len(obs);p=fit(obs);err=[float(np.linalg.norm(proj(p,q['row'])-q['pixel']))for q in obs];loo=[float(np.linalg.norm(proj(fit(obs[:i]+obs[i+1:]),q['row'])-q['pixel']))for i,q in enumerate(obs)];rngs=[float(np.linalg.norm(p-cam(q['row'],q['pixel'])[0]))for q in obs];o=dict(name=k,world=p.tolist(),reprojectionPx=err,leaveOnePx=loo,medianRangeM=float(np.median(rngs)),medianPx=float(np.median(err)),looMedianPx=float(np.median(loo)));out.append(o);print(k,'med',round(o['medianPx'],2),'loo',round(o['looMedianPx'],2),'range',round(o['medianRangeM']),flush=True)
(R/'original-corridor-middle-left-intermediate-roof-fit-private.json').write_text(json.dumps(out,indent=2))
