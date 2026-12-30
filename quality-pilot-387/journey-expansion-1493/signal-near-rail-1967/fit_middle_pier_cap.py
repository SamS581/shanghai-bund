"""Train-only static pier cap corner triangulation and physically constrained
rectangular cap fit; source marks archived privately. No held access."""
import json,numpy as np,math
from pathlib import Path
from scipy.optimize import least_squares
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load((P/'middle-pier-target-train-cameras-private.json').open())};M=json.load((P/'middle-pier-cap-training-marks-private.json').open());labels=['frontNorth','frontSouth','backNorth','backSouth'];raw=[]
def camera(row):
 c=C[int(row)];assert c['role']=='train';return np.array(c['principal']),c['focal'],np.array(c['nativeFrame']),B@np.array(c['cameraLocalM'])
def project(q,row):
 pr,F,A,O=camera(row);v=(q-O)@A.T;return pr+F*v[:2]/v[2]
for k in labels:
 A0=[];b=[];rows=[]
 for r,rec in M.items():
  if k not in rec:continue
  pr,F,A,O=camera(r);d=np.r_[(np.array(rec[k])-pr)/F,1.]@A;d/=np.linalg.norm(d);J=np.eye(3)-np.outer(d,d);A0.append(J);b.append(J@O);rows.append(r)
 assert len(rows)>=3
 q=np.linalg.lstsq(np.concatenate(A0),np.concatenate(b),rcond=None)[0];raw.append(q);print(k,np.round(q,4),[(r,round(float(np.linalg.norm(project(q,r)-M[r][k])),2))for r in rows])
raw=np.array(raw);center=raw.mean(0);long=(raw[0]+raw[2]-raw[1]-raw[3])/2;short=(raw[2]+raw[3]-raw[0]-raw[1])/2
# model level rectangular cap; simply preserve actual train fit if valid
ang=math.atan2(long[1],long[0]);initial=np.r_[center,ang,np.linalg.norm(long[:2]),np.linalg.norm(short[:2])]
def corners(p):
 c=p[:3];a=p[3];u=np.array([math.cos(a),math.sin(a),0]);v=np.array([u[1],-u[0],0]);l,w=p[4:];return np.array([c+u*l/2-v*w/2,c-u*l/2-v*w/2,c+u*l/2+v*w/2,c-u*l/2+v*w/2])
obs=[(r,labels.index(k),np.array(x))for r,d in M.items()for k,x in d.items()if k in labels]
def res(p):
 q=corners(p);return np.concatenate([project(q[i],r)-x for r,i,x in obs])
fit=least_squares(res,initial,loss='soft_l1',f_scale=2);q=corners(fit.x);err=np.linalg.norm(res(fit.x).reshape(-1,2),axis=1);print('fit',fit.x,'errors',np.round(err,2),'median/p90',np.median(err),np.percentile(err,90));report=dict(corners={k:v.tolist()for k,v in zip(labels,q)},rawCorners={k:v.tolist()for k,v in zip(labels,raw)},parameters=fit.x.tolist(),trainingCount=len(obs),trainErrorsPx=err.tolist(),trainMedianPx=float(np.median(err)),trainP90Px=float(np.percentile(err,90)),gate=dict(maxTrainMedianPx=4,maxTrainP90Px=8,minHeldViews=2,minHeldCornersPerView=2,maxHeldMedianPx=6,maxHeldPerViewMedianPx=9),limits='Level rectangular cap top source fit only. Not cap thickness, full stone base, mast geometry, grade or original survey dimensions.')
report['passTraining']=bool(report['trainMedianPx']<=4 and report['trainP90Px']<=8 and fit.x[4]>fit.x[5]>0);(P/'middle-pier-cap-frozen-private.json').write_text(json.dumps(report,indent=2));print('pass',report['passTraining'])
