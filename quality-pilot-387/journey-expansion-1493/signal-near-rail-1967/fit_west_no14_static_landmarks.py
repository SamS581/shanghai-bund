"""Train-only static source roof point triangulation; compare native geometry
without modifying it or re-solving cameras."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
C={q['row']:q for q in json.load((P/'west-no14-heritage-train-cameras-private.json').open())};M=json.load((P/'west-no14-landmarks-train-private.json').open());assert M['role']=='train'
def project(c,W):
 O=B@np.array(c['cameraLocalM']);v=(W-O)@np.array(c['nativeFrame']).T
 return np.array(c['principal'])+c['focal']*v[:2]/v[2]
N=json.load((P/'west-no14-native-detailed-facade-uv-private.json').open())['objects']
roof=[x for x in N if any(k in x['name']for k in ('roof coping','solid front masonry','physical crown step','solid front roof','flag pole'))]
V=np.concatenate([np.array(x['vertices'])for x in roof]);names=[x['name']for x in roof for _ in x['vertices']]
out=[]
for name,marks in M['targets'].items():
 rays=[];origins=[]
 for k,m in marks.items():
  c=C[int(k)];o=B@np.array(c['cameraLocalM']);d=np.array([(m[0]-c['principal'][0])/c['focal'],(m[1]-c['principal'][1])/c['focal'],1.])@np.array(c['nativeFrame']);d/=np.linalg.norm(d);rays.append(d);origins.append(o)
 I=np.eye(3);A=np.array([I-np.outer(d,d)for d in rays]);q0=np.linalg.lstsq(A.reshape(-1,3),np.array([a@o for a,o in zip(A,origins)]).ravel(),rcond=None)[0]
 def res(q):return np.concatenate([(project(C[int(k)],q)-np.array(m))*650/C[int(k)]['focal']for k,m in marks.items()])
 q=least_squares(res,q0,loss='soft_l1',f_scale=2,max_nfev=100).x;e=np.linalg.norm(res(q).reshape(-1,2),axis=1);ds=np.linalg.norm(V-q,axis=1);idx=int(ds.argmin())
 rec=dict(name=name,point=q.tolist(),trainMedian650=float(np.median(e)),trainP90650=float(np.percentile(e,90)),trainMax650=float(max(e)),baselineM=float(max(np.linalg.norm(a-b)for a in origins for b in origins)),nearestNativeDistanceM=float(ds[idx]),nearestNativeObject=names[idx],nearestNativePoint=V[idx].tolist(),passTrain=bool(np.median(e)<=3.5 and np.percentile(e,90)<=6.5 and max(e)<=9))
 out.append(rec);print(name,'med/P90',round(rec['trainMedian650'],2),round(rec['trainP90650'],2),'native delta',round(rec['nearestNativeDistanceM'],2),'pass',rec['passTrain'])
report=dict(landmarks=out,heldGates=dict(median650Max=4,p90650Max=8,max650Max=10,minimumIndependentViews=2),limits='Training-only source static roof triangulation against retained exact native vertices (nearest vertex not a surface-distance claim). No fitting native geometry or source cameras.')
(P/'west-no14-static-landmarks-frozen-private.json').write_text(json.dumps(report,indent=2))
