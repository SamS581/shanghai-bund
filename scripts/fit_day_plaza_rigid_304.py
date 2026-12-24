"""Fit localized day metric similarity using independently observed lamp shades.
Fit only training photos, holdout labels excluded from optimization.
3D rigid similarity and a bounded vertical offset from ground-plane fit."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('ground',type=Path);p.add_argument('align',type=Path);p.add_argument('lamps',type=Path);p.add_argument('labels',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True)
j=json.load(open(a.align));r=json.load(open(a.lamps));m=json.load(open(a.dataset/'manifest.json'));k=np.array(json.load(open(a.ground))['planeYXZ']);k2=np.array(r['targetPlane']);anchor=np.array(j['anchorM']);labels=json.load(open(a.labels))
row={v['photoId']:v for v in m['views'] if v['provenance']=='public'};world={int(p['lamp']):np.array(p['world']) for v in r['views'] for p in v['projections']}
assert len(world)>=8
obs=[]
for name,marks in labels.items():
 v=row[name];C=np.array(v['cameraWorldM']);R=Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();K=np.array(v['K'])
 for i,u,w in marks:obs.append((name,v['role'],i,C,R,K,np.array([2*u,2*w])))
train=[v for v in obs if v[1]=='train'];hold=[v for v in obs if v[1]!='train']
assert len(train)>=10
def transform(p,P):
 s,deg,dx,dz,dy=p
 ns=np.array([-k[0],1,-k[1]]);ns/=np.linalg.norm(ns)
 nt=np.array([-k2[0],1,-k2[1]]);nt/=np.linalg.norm(nt)
 cross=np.cross(ns,nt);ang=np.arctan2(np.linalg.norm(cross),np.dot(ns,nt))
 Q=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-9)*ang).as_matrix()
 Q=Rotation.from_rotvec(-np.deg2rad(deg)*nt).as_matrix()@Q
 A=np.array([anchor[0],anchor@k[:2]+k[2],anchor[1]])
 B2=anchor+np.array([dx,dz]);B=np.array([B2[0],B2@k2[:2]+k2[2]+dy,B2[1]])
 return (P-B)@Q/s+A
def predict(p,o):
 name,role,i,C,R,K,uv=o;P=transform(p,world[i]);q=(P-C)@R.T;return (K@q)[:2]/q[2],q[2]
def res(p,obs):
 E=[]
 for o in obs:
  u,d=predict(p,o);E.extend(u-o[-1] if d>0.25 else [500,500])
 return np.array(E)
x=np.array(j['best']['parameters']+[0.]);opt=least_squares(lambda q:res(q,train),x,bounds=([.25,-18,-12,-12,-.5],[.85,18,12,12,.5]),loss='soft_l1',f_scale=8,max_nfev=300)
def err(p,obs):
 e=res(p,obs).reshape(-1,2);return np.linalg.norm(e,axis=1)
v=[]
for o in obs:
 pred0,_=predict(x,o);pred,_=predict(opt.x,o);v.append({'photoId':o[0],'role':o[1],'lamp':o[2],'label':o[-1].tolist(),'initial':pred0.tolist(),'fitted':pred.tolist(),'initialErrorPx':float(np.linalg.norm(pred0-o[-1])),'fittedErrorPx':float(np.linalg.norm(pred-o[-1]))})
rep={'fitParameters':opt.x.tolist(),'initialParameters':x.tolist(),'trainCount':len(train),'holdoutCount':len(hold),'trainMedianInitialPx':float(np.median(err(x,train))),'trainMedianFitPx':float(np.median(err(opt.x,train))),'holdoutMedianInitialPx':float(np.median(err(x,hold))) if hold else None,'holdoutMedianFitPx':float(np.median(err(opt.x,hold))) if hold else None,'views':v,'limits':'Lamp annotations manually identified on source images and provisional projected order. Match identity and 3D fixture survey accuracy not guaranteed. Scale/vertical fit only local; independent holdout validation required.'}
(a.out/'report.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='views'})
