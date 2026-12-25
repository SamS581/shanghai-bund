"""Triangulate nearest visible south-side strip from actual native training
perspectives. Other side windows blocked by HSBC; do not infer measured depth
from its facade. Actual south wall extent behind observed strip is unknown."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
p=Path('quality-pilot-387/customs-side-672');d=p.parent/'customs-front-661';m=json.load(open(d/'main-facade-663-report-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);M={int(s['key'].split('view-')[1]):s for s in json.load(open(p/'manifest.json'))['sources']}
obs={165:[(603,615),(603,770)],190:[(636,629),(636,765)],215:[(660,648),(660,758)],240:[(676,654),(676,752)],265:[(685,664),None]}
def xyz(v):
 P=C+E*v[0]+N*v[1];return np.array([[P[0],v[2],P[1]],[P[0],v[3],P[1]]])
def project(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[:,:2]/v[:,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
def err(v,ks):
 a=[]
 for k in ks:
  q=project(xyz(v),k)
  for j,u in enumerate(obs[k]):
   if u is not None:a.extend(q[j]-u)
 return np.array(a)
def fit(ks):return least_squares(lambda v:err(v,ks),[-4.,-20.5,25.5,10.],bounds=([-12,-30,20,4],[2,-12,32,16]),loss='soft_l1',f_scale=3).x
x=fit(list(obs));e=np.linalg.norm(err(x,list(obs)).reshape(-1,2),axis=1);loo=[]
for k in obs:loo.extend(np.linalg.norm(err(fit([j for j in obs if j!=k]),[k]).reshape(-1,2),axis=1))
rep={'stripEOffsetM':float(x[0]),'stripAlongN_M':float(x[1]),'topY':float(x[2]),'bottomY':float(x[3]),'worldM':xyz(x).tolist(),'medianFitPx':float(np.median(e)),'medianLOOPx':float(np.median(loo)),'p90LOOPx':float(np.percentile(loo,90)),'observations':obs,'limits':'Only nearest south-side strip is visible across views. Actual wall rear occluded; do not claim five measured strips.'};(p/'south-side-strip-675-private.json').write_text(json.dumps(rep,indent=2));print(rep)
