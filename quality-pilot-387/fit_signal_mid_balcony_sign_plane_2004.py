"""Triangulate actual source sign rectangle on rear sloped guard panel and
fit planar rectangular support; recover shape/pose, not text or identity."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'mid-balcony-angled-stair-source-camera-private.json').read_text())};m=json.loads((R/'mid-balcony-sign-corner-marks-private.json').read_text())['training']
def project(P,i):
 q=cal[i];v=(np.asarray(q['cameraFrame'])@(P-C[i]).T).T;return np.asarray(q['principal'])+q['focalPx']*v[:,:2]/v[:,2:3]
def ray(p,i):
 q=cal[i];v=np.asarray(q['cameraFrame']).T@np.r_[(np.asarray(p)*1.5-np.asarray(q['principal']))/q['focalPx'],1.];return v/np.linalg.norm(v)
P=[]
for j in range(4):
 A=[];B=[]
 for i,s in m.items():
  i=int(i);v=ray(s[j],i);M=np.eye(3)-np.outer(v,v);A.append(M);B.append(M@C[i])
 P.append(np.linalg.lstsq(np.sum(A,0),np.sum(B,0),rcond=None)[0])
P=np.array(P);center=P.mean(0);u=(P[1]-P[0]+P[2]-P[3])/2;w=np.linalg.norm(u);u/=w;v=(P[3]-P[0]+P[2]-P[1])/2;h=np.linalg.norm(v);v-=u*np.dot(u,v);v/=np.linalg.norm(v);n=np.cross(u,v);rot=Rotation.from_matrix(np.stack([u,v,n],axis=1)).as_rotvec()
uv=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
def corners(x):
 r=Rotation.from_rotvec(x[3:6]).as_matrix();return x[:3]+uv[:,0:1]*np.exp(x[6])*r[:,0]+uv[:,1:2]*np.exp(x[7])*r[:,1]
def res(x):return np.concatenate([(project(corners(x),int(i))-np.asarray(s)*1.5).ravel()for i,s in m.items()])
f=least_squares(res,np.r_[center,rot,np.log(w),np.log(h)],loss='soft_l1',f_scale=3.)
X=corners(f.x);E=np.linalg.norm(res(f.x).reshape(-1,2),axis=1);print('corners',X,'dimensions',np.exp(f.x[6:]),'median',np.median(E),'max',np.max(E),flush=True)
d={'corners':X.tolist(),'center':X.mean(0).tolist(),'widthM':float(np.exp(f.x[6])),'heightM':float(np.exp(f.x[7])),'residualsNativePx':E.tolist()};(R/'mid-balcony-sign-plane-fit-private.json').write_text(json.dumps(d,indent=2))
pub={'trainingViews':len(m),'widthM':d['widthM'],'heightM':d['heightM'],'medianNativePx':float(np.median(E)),'maximumNativePx':float(np.max(E)),'limits':'Approximate rectangle fitted from visible blurred source corners. No readable text inferred; source texture provenance kept private. No independent sign corner visibility in reserves.'};print(pub);(R/'mid-balcony-sign-plane-fit-public.json').write_text(json.dumps(pub,indent=2))
