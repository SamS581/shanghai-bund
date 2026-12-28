"""Triangulate a visible repeated scenic lifebuoy center from training views,
validate independent centers and estimate a vertical circular diameter from
held-out-free training endpoints. Private mark values are external inputs."""
import json,numpy as np
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'cd-straight-guard-source-camera-private.json').read_text())};marks=json.loads((R/'cd-lifebuoy-marks-private.json').read_text());W=800;H=560;f=620*.8
def ray(i,p):
 A=np.asarray(cal[i]['cameraFrame']);d=np.array([(p[0]-W/2)/f,(p[1]-H/2)/f,1.])@A;return d/np.linalg.norm(d)
def project(i,P):
 A=np.asarray(cal[i]['cameraFrame']);q=A@(P-C[i]);return np.array([W/2+f*q[0]/q[2],H/2+f*q[1]/q[2]])
A=[];B=[]
for k,v in marks['training'].items():
 i=int(k);d=ray(i,v['center']);M=np.eye(3)-np.outer(d,d);A.append(M);B.append(M@C[i])
P=np.linalg.lstsq(np.vstack(A),np.hstack(B),rcond=None)[0];res={}
for part in ['training','reserve']:res[part]=[float(np.linalg.norm(project(int(k),P)-v['center'])) for k,v in marks[part].items()]
fit=json.loads((R/'cd-straight-guard-supported-line-fit-private.json').read_text());a,b=[np.array(p) for p in fit['approxAttachmentPoints']];u=b-a;u[1]=0;u/=np.linalg.norm(u);v=np.array([0,1,0.]);n=np.cross(u,v);n*=np.sign(n[0])
dists=[]
for k,ss in marks['training'].items():
 i=int(k)
 for x in ss['edge']:
  d=ray(i,x);t=np.dot(n,P-C[i])/np.dot(n,d);p=C[i]+t*d;dists.append(np.linalg.norm(p-P))
r=float(np.median(dists));along=float(np.dot(P-a,u));landward=float(np.dot(P-a,n));h=float(P[1]-(a[1]+(b[1]-a[1])*along/np.linalg.norm((b-a)*[1,0,1])))
print('train',res['training'],'reserve',res['reserve'],'radius',r,'along',along,'edge',landward,'vertical from rail',h)
out=dict(center=P.tolist(),radiusM=r,edgeDistancesM=dists,residualsPx=res,alongM=along,railPlaneOffsetM=landward,heightRelativeToRailM=h)
(R/'cd-lifebuoy-fit-private.json').write_text(json.dumps(out,indent=2))
