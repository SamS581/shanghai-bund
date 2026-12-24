"""Triangulate clearly visible Oriental Pearl tower feature centers from
six separated training panoramas. Photo pixel measurements are manual with
~1–3 pixel uncertainty at the 4096x2048 diagnostic resolution."""
import json,numpy as np
from pathlib import Path
from landmark_depth_proxies import mesh
P,F=mesh();use=(P[:,0]<950)&(P[:,2]>-300)&(P[:,2]<-150)
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);rows=[]
xy={'upperSphere':[[111,180],[119,180],[119,178],[129,179],[137,175],[140,170]],'lowerSphere':[[115,305],[119,305],[119,302],[129,296],[137,294],[140,288]],'smallSphere':[[112,134],[119,133],[119,132],[129,132],[137,130],[140,128]],'antennaTip':[[112,73],[119,71],[119,71],[128,72],[137,69],[140,62]]}
for k in np.linspace(0,len(poses)-1,6).astype(int):
 q=poses[k];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);v=(P-C)@Q;n=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi))*2048/(2*np.pi)-.5;y=(.5-np.arcsin(v[:,1]/n)/np.pi)*1024-.5;cx=np.median(u[use]);x0=int(cx)-66;y0=max(0,int(y[use].min())-18);rows.append((q,C,Q,x0,y0))
def ray(p,row):
 q,C,Q,x0,y0=row
 # Crop is taken at doubled resolution of 2048x1024 semantic grid.
 u=(x0*2+p[0]+.5)/(4096)*2*np.pi;lat=(.5-(y0*2+p[1]+.5)/2048)*np.pi
 return np.array([np.sin(u)*np.cos(lat),np.sin(lat),-np.cos(u)*np.cos(lat)])@Q.T
def solve(C,V):
 A=np.eye(3)[None]-V[:,:,None]*V[:,None,:];return np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,C))
def proj(p,row):
 q,C,Q,x0,y0=row;v=(p-C)@Q;n=np.linalg.norm(v);u=(np.arctan2(v[0],-v[2])%(2*np.pi))*4096/(2*np.pi)-.5;y=(.5-np.arcsin(v[1]/n)/np.pi)*2048-.5;return np.array([(u-2*x0+2048)%4096-2048,y-2*y0])
out={}
C=np.array([r[1] for r in rows])
for key,uv in xy.items():
 V=np.array([ray(p,row) for p,row in zip(uv,rows)]);p=solve(C,V);err=np.array([np.linalg.norm(proj(p,r)-q) for r,q in zip(rows,uv)]);loo=[]
 for i in range(len(rows)):
  keep=np.arange(len(rows))!=i;pp=solve(C[keep],V[keep]);loo.append(np.linalg.norm(proj(pp,rows[i])-uv[i]))
 out[key]={'worldM':p.tolist(),'fitMedianPixels':float(np.median(err)),'looMedianPixels':float(np.median(loo)),'looMaxPixels':float(max(loo))}
print(json.dumps(out,indent=2));Path('landmark-projection-311/triangulated.json').write_text(json.dumps(out,indent=2))
