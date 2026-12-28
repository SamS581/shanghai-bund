"""Refine scenic observed ring appearance from independent multi-view
training contour, holding reserve outlines out. No functional safety claim."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'cd-straight-guard-source-camera-private.json').read_text())}
q=json.loads((R/'cd-lifebuoy-fit-private.json').read_text());marks=json.loads((R/'cd-lifebuoy-contours-private.json').read_text());P=np.asarray(q['center']);radius=q['radiusM'];fit=json.loads((R/'cd-straight-guard-supported-line-fit-private.json').read_text());a,b=[np.array(p) for p in fit['approxAttachmentPoints']];u=b-a;u[1]=0;u/=np.linalg.norm(u);v=np.array([0,1,0.]);n=np.cross(u,v);n*=np.sign(n[0])
ths=np.linspace(0,2*np.pi,144,endpoint=False);f=620*.8
def project(i,P):
 A=np.asarray(cal[i]['cameraFrame']);q=(np.atleast_2d(P)-C[i])@A.T;return np.stack([400+f*q[:,0]/q[:,2],280+f*q[:,1]/q[:,2]],axis=-1)
def params(x):
 rot=Rotation.from_rotvec(x[0]*u+x[1]*v).as_matrix();U=rot@u;V=rot@v;Q=P+x[2]*u+x[3]*v+x[4]*n;r=radius*x[5];return Q,U,V,r
def outline(x):
 Q,U,V,r=params(x);return Q+r*(np.cos(ths)[:,None]*U+np.sin(ths)[:,None]*V)
def compare(x,part):
 pts=outline(x);res=[]
 for k,m in marks[part].items():
  z=project(int(k),pts);obs=np.asarray(m);res.extend(np.linalg.norm(obs[:,None]-z[None,:],axis=-1).min(axis=1))
 return np.array(res)
def cost(x):
 return np.r_[compare(x,'training'),x[2:5]*12,(x[5]-1)*6]
x0=np.r_[0.,0.,0.,0.,0.,1.];lo=[-1.1,-.8,-.12,-.12,-.12,.7];hi=[1.1,.8,.12,.12,.12,1.3]
opts=[least_squares(cost,np.r_[t,0.,0.,0.,0.,1.],bounds=(lo,hi),loss='soft_l1') for t in [-.8,-.4,0,.4,.8]];x=min(opts,key=lambda z:z.cost).x
Q,U,V,r=params(x);res={part:{'baselineMedianPx':float(np.median(compare(x0,part))),'candidateMedianPx':float(np.median(compare(x,part)))}for part in ['training','reserve']}
print('orientation',x.tolist(),'errors',res);out=dict(center=Q.tolist(),majorAxis=U.tolist(),secondAxis=V.tolist(),radiusM=float(r),orientationRadians=x[:2].tolist(),residuals=res)
(R/'cd-lifebuoy-orientation-fit-private.json').write_text(json.dumps(out,indent=2))
