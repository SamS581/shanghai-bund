"""Visual-only promenade shade canopies: triangulate recognizable stone/
trunk junction and roof-center appearance in distinct training photos.
Physical roof radius estimated by backprojecting visible rim on fitted
height plane; no functional equipment or engineering modeled."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.load(open(R/'original-corridor-next-west-reference-cameras-private.json'))+json.load(open(R/'original-corridor-next-west-extra-cameras-private.json'))};A=json.load(open(R/'original-corridor-next-canopy-robust-annotations-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load(open(R/'original-corridor-next-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V))
def fit(rows):
 mat=[];rhs=[]
 for i,x,y in rows:
  q=C[i];assert q['part']=='train';M=np.asarray(q['cameraFrame']);c=np.asarray(q['cameraLocalM']);d=M.T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.];d/=np.linalg.norm(d);N=np.eye(3)-np.outer(d,d);mat.append(N);rhs.append(N@c)
 p=np.linalg.lstsq(np.concatenate(mat),np.concatenate(rhs),rcond=None)[0]
 def fun(v):
  rr=[]
  for i,x,y in rows:
   q=C[i];w=np.asarray(q['cameraFrame'])@(v-np.asarray(q['cameraLocalM']));rr.extend(np.asarray(q['principal'])+q['focalPx']*w[:2]/w[2]-[x,y])
  return rr
 o=least_squares(fun,p,loss='soft_l1',f_scale=3);e=np.linalg.norm(np.asarray(fun(o.x)).reshape(-1,2),axis=1);return B@o.x,e.tolist()
out=[]
for k,v in A.items():
 a,ea=fit(v['base']);b,eb=fit(v['roof']);i=int(np.argmin(np.linalg.norm(V[:,15,:2]-a[:2],axis=1)));s=V[i,0];e=V[i,-1];line=e-s;t=(a[:2]-s[:2])@line[:2]/(line[:2]@line[:2]);g=s[2]+t*line[2];rad=[]
 for row,x,y in v['rim']:
  q=C[row];O=B@np.asarray(q['cameraLocalM']);ray=B@np.asarray(q['cameraFrame']).T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.];p=O+(b[2]-O[2])*ray/ray[2];rad.append(float(np.linalg.norm(p[:2]-b[:2])))
 rec=dict(label=k,base=a.tolist(),roof=b.tolist(),baseErrorsPx=ea,roofErrorsPx=eb,station=float(ss[i]),baseHeightAboveDeck=float(a[2]-g),roofHeightAboveDeck=float(b[2]-g),axisMismatchM=float(np.linalg.norm(a[:2]-b[:2])),rimRadiusM=rad,limits='Training source landmark triangulation. Rim radii projected onto approximate roof center height; profile modeled visual-only.')
 out.append(rec);print(rec,flush=True)
(R/'original-corridor-next-canopy-fits-private.json').write_text(json.dumps(out,indent=2))
