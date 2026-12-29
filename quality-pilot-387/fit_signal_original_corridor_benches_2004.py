"""Triangulate selected corresponding bench endpoints; reject inconsistent
matches. Additional source single-view candidates are separately marked as
inferred placements, with physical no-overlap checks against hedge/paving."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');c={q['row']:q for q in json.load(open(R/'original-corridor-west-reference-cameras-private.json'))};A=json.load(open(R/'original-corridor-west-annotations-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load(open(R/'original-corridor-refined-deck-private.json'));H=json.load(open(R/'original-corridor-hedge-fit-private.json'));land=np.array(D['landedge']);shore=np.array(D['shore']);front=np.array(H['front']);ss=np.linspace(D['stationStart'],D['stationEnd'],len(land));u=front[:,:2]-shore[:,:2];u/=np.linalg.norm(u,axis=1)[:,None]
def fit(rows):
 mat=[];rhs=[]
 for i,p in rows:
  q=c[i];assert q['part']=='train';M=np.asarray(q['cameraFrame']);O=np.asarray(q['cameraLocalM']);d=M.T@np.r_[(np.array(p)-q['principal'])/q['focalPx'],1.];d/=np.linalg.norm(d);N=np.eye(3)-np.outer(d,d);mat.append(N);rhs.append(N@O)
 p=np.linalg.lstsq(np.concatenate(mat),np.concatenate(rhs),rcond=None)[0]
 def fun(v):
  out=[]
  for i,t in rows:
   q=c[i];z=np.asarray(q['cameraFrame'])@(v-np.asarray(q['cameraLocalM']));out.extend(np.asarray(q['principal'])+q['focalPx']*z[:2]/z[2]-t)
  return out
 o=least_squares(fun,p,loss='soft_l1',f_scale=3);v=B@o.x;k=int(np.argmin(np.linalg.norm(land[:,:2]-v[:2],axis=1)));slope=(land[k,2]-shore[k,2])/max(.01,np.linalg.norm(land[k,:2]-shore[k,:2]));ground=land[k,2]+slope*((v[:2]-land[k,:2])@u[k]);return v,float(np.max(np.linalg.norm(np.asarray(fun(o.x)).reshape(-1,2),axis=1))),ss[k],float(v[2]-ground)
pairs=json.load(open(R/'original-corridor-bench-pairs-private.json'));selected=[];rejected=[]
for aa,bb in pairs:
 a,b=tuple(aa),tuple(bb);PA=A[str(a[0])]['benches'][a[1]];PB=A[str(b[0])]['benches'][b[1]]
 p=fit([(a[0],PA[0]),(b[0],PB[0])]);q=fit([(a[0],PA[1]),(b[0],PB[1])]);length=float(np.linalg.norm(p[0]-q[0]));rec=dict(track=[a,b],length=length,endpoints=[p[0].tolist(),q[0].tolist()],maxPx=max(p[1],q[1]),heights=[p[3],q[3]],method='two-view endpoint triangulation')
 if rec['maxPx']<5 and 2.4<length<4.7 and abs(p[3]-q[3])<.28 and min(p[3],q[3])>.10 and max(p[3],q[3])<.8:selected.append(rec)
 else:rejected.append(rec)
# Additional source-photo projected centers: choose non-overlapping photo-
# backed inferred benches that lie on the planned landward paving. Their
# floor/shape is approximated; no synthetic repeated positions.
a=json.load(open(R/'original-corridor-west-projected-features-private.json'))['benches']
for p in sorted(a,key=lambda z:z['station']):
 v=np.asarray(p['world']);c0=v.mean(0);i=int(np.argmin(np.linalg.norm(front[:,:2]-c0[:2],axis=1)));off=(c0[:2]-front[i,:2])@u[i];length=float(np.clip(p['length'],2.6,4.2))
 if not -4.1<off<-.65:continue
 if any(np.linalg.norm(c0[:2]-np.mean(np.asarray(q['endpoints']),axis=0)[:2])<(.5*(length+q['length'])+.40) for q in selected):continue
 v0=v[1]-v[0];v0[2]=0.;v0/=np.linalg.norm(v0);selected.append(dict(track=[[p['row']]],length=length,endpoints=[(c0-v0*length/2).tolist(),(c0+v0*length/2).tolist()],maxPx=None,heights=[.45,.45],method='single training-view ground-relative plane projection, inferred'))
out=dict(selected=selected,rejected=rejected,limits='Three or fewer cross-view bench pairs pass geometric/reprojection constraints; other non-overlapping source projections remain explicitly inferred. Profile is a modeled repeated wood/stone appearance, no exact scan.')
(R/'original-corridor-bench-fits-private.json').write_text(json.dumps(out,indent=2));print('qualified',sum(p['maxPx'] is not None for p in selected),'inferred',sum(p['maxPx'] is None for p in selected),'rejected',len(rejected),flush=True)
for p in selected:print(p['track'],round(p['length'],2),p['maxPx'],p['heights'],flush=True)
