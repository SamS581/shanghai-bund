"""Piecewise affine horizontal correction of the entire connected physical
hotel building/atlas plates. Four measured front vertical edges are
exact constraints; unobserved rear corners follow a bounded similarity.
No vertical scaling or independently floating textured plates."""
from pathlib import Path
import json,numpy as np
from scipy.spatial import ConvexHull,Delaunay
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');p=json.load(open(O/'hotel-architecture-corner-fit-private.json'));old=np.array(p['priorCornersXZ']);new=np.array(p['fittedCornersXZ']);s=json.load(open(O/'hotel-architecture-similarity-private.json'));R=np.array(s['rotation'])*s['horizontalScale'];off=np.array(s['translationXZ']);src=json.load(open(O/'local-hotel-surfaces-private.json'));V=np.array(src['1759 Oriental Hotel native geometry constrained exterior']['vertices']);xz=V[:,[0,1]]*np.array([1,-1]);hull=xz[ConvexHull(xz).vertices]
def distseg(p):
 a=old[:-1];B=old[1:]-a;t=np.clip(np.sum((p-a)*B,axis=1)/np.sum(B*B,axis=1),0,1);d=np.linalg.norm(p-a-B*t[:,None],axis=1);i=np.argmin(d);return float(d[i]),i,float(t[i])
A=list(old);B=list(new)
for p0 in hull:
 if min(np.linalg.norm(old-p0,axis=1))<.20:continue
 d,i,t=distseg(p0);pred=p0@R+off
 # Near front lip/trim/roof protrusions inherit the corresponding front
 # corner displacement; smoothly return to rear similarity after 3m.
 blend=np.clip(1-d/3.,0,1);delta=(new[i]-old[i])*(1-t)+(new[i+1]-old[i+1])*t
 A.append(p0);B.append(pred*(1-blend)+(p0+delta)*blend)
A=np.array(A);B=np.array(B);tri=Delaunay(A);rat=[]
for k in tri.simplices:
 a=A[k];b=B[k];r=np.linalg.det((b[1:]-b[0]).T)/np.linalg.det((a[1:]-a[0]).T);rat.append(float(r))
print('control triangles ratio',rat);assert min(rat)>.12,'warp folded or near collapse'
def warp(p):
 idx=tri.find_simplex(p,tol=1e-7);out=p@R+off;ok=idx>=0
 T=tri.transform[idx[ok],:2];d=p[ok]-tri.transform[idx[ok],2];bc=np.einsum('nij,nj->ni',T,d);bc=np.c_[bc,1-bc.sum(1)]
 out[ok]=np.einsum('ni,nij->nj',bc,B[tri.simplices[idx[ok]]]);return out,ok
out={};records={}
for name,d in src.items():
 p=np.array(d['vertices']);z=p[:,[0,1]]*np.array([1,-1]);q,ok=warp(z);v=p.copy();v[:,0]=q[:,0];v[:,1]=-q[:,1]
 key='hotel-physical'if name.startswith('1759 ')else name.split('[')[1].split(']')[0].replace(', ','-')
 np.savez_compressed(O/f'hotel-connected-warp-{key}-private.npz',oldVertices=p,newVertices=v)
 shift=np.linalg.norm(v-p,axis=1)
 records[name]={'vertices':len(p),'insideAffineHullFraction':float(ok.mean()),'horizontalDisplacementM':np.quantile(shift,[0,.5,1]).tolist(),'unchangedVertical':bool(np.array_equal(v[:,2],p[:,2]))}
 print(name,records[name])
(O/'hotel-connected-warp-controls-private.json').write_text(json.dumps({'controlsOldXZ':A.tolist(),'controlsNewXZ':B.tolist(),'triangles':tri.simplices.tolist()},indent=2))
(O/'hotel-connected-warp-public.json').write_text(json.dumps({'limits':'Actual facade corner-constrained horizontal warp of connected hotel physical mesh and all existing fixed wall plates. Rear footprint similarity inferred, original vertical heights unchanged. No texture rebake yet; actual source reserve render required.','controlCount':len(A),'affineTriangleAreaRatios':rat,'meshes':records},indent=2))
