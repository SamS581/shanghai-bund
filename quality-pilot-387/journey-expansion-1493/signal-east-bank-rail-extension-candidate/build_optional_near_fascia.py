"""Optional narrow source-visible near wall fascia to prior modeled ground.
Not actual wall dimensions; no hidden terrestrial/river excavation or route.
"""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;J=D.parent;g=json.load(open(D/'raised-terrace-rail-and-landing-public.json'));q=np.array(g['landing']['floorBoundaryXYZ'])
L,R=q[3],q[2];s=np.linspace(.001,.999,65);P=L+s[:,None]*(R-L)
d=(R-L)[[0,2]];d/=np.linalg.norm(d);n=np.array([-d[1],d[0]])
a=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');T=a['V'][a['F']].astype(float);X=T[:,:,[0,2]];lo=P[:,[0,2]].min(0)-.2;hi=P[:,[0,2]].max(0)+.2;ok=((X.max(1)>=lo).all(1)&(X.min(1)<=hi).all(1));T=T[ok];X=T[:,:,[0,2]]
def support(XZ):
 a=X[:,1]-X[:,0];b=X[:,2]-X[:,0];c=XZ-X[:,0];det=a[:,0]*b[:,1]-a[:,1]*b[:,0];ok=np.abs(det)>1e-9;det=np.where(ok,det,1);u=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det;v=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/det;ok&=(u>=0)&(v>=0)&(u+v<=1);y=T[:,0,1]+u*(T[:,1,1]-T[:,0,1])+v*(T[:,2,1]-T[:,0,1]);return float(y[ok].max())if ok.any()else None
# Only the source-visible inland-facing side, under the fitted near rail.
# Exact near floor line remains unchanged. Tiny 10cm nominal masonry thickness.
xz=P[:,[0,2]];y=P[:,1];low=[support(x)for x in xz];assert all(x is not None for x in low);low=np.array(low)-.015
# Thickness extends 0.10m inward, not beyond river edge. Top meets floor's
# underside at y-.18, but for shallow end where prior ground higher than
# slab underside the panel is unnecessary. Use top at y-.003 and slightly
# overlapping floor edge to cover visible fascia continuously.
left=xz-.045*n;right=xz+.055*n
v=np.stack([np.stack([left,right,right,left],1)[:,:,0],np.stack([y-.003,y-.003,low,low],1),np.stack([left,right,right,left],1)[:,:,1]],-1).reshape(-1,3)
faces=[(3,2,1,0)];mats=[6]
for i in range(len(P)-1):
 k=i*4
 for j in range(4):
  jj=(j+1)%4;faces.append((k+j,k+jj,k+jj+4,k+j+4));mats.append(2 if j in (1,3) else 6)
k=(len(P)-1)*4;faces.append((k,k+1,k+2,k+3));mats.append(6)
f=[];M=[]
for f0,m in zip(faces,mats):
 for j in range(1,len(f0)-1):f.append((f0[0],f0[j],f0[j+1]));M.append(m)
f=np.array(f,int);qq=v-v.mean(0)
# Irregular non-convex bottom geometry: check winding and reverse entire mesh
# based signed volume rather than centroid per-face.
ed=np.r_[f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]];keys=np.ravel_multi_index((np.minimum(ed[:,0],ed[:,1]),np.maximum(ed[:,0],ed[:,1])),(len(v),len(v)));_,iv,ct=np.unique(keys,return_inverse=True,return_counts=True);assert (ct==2).all() and (np.bincount(iv,weights=np.where(ed[:,0]<ed[:,1],1,-1))==0).all()
vol=np.einsum('ij,ij->i',qq[f[:,0]],np.cross(qq[f[:,1]],qq[f[:,2]])).sum()/6
if vol<0:f=f[:,::-1];vol=-vol
assert vol>0
v=v.astype(np.float32);A=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1);assert A.min()>1e-8
UV=np.stack([(v[f][:,:,[0,2]]-xz[0])@d,v[f][:,:,1]],axis=2).astype(np.float32)
np.savez_compressed(D/'optional-near-visible-stone-fascia-unselected.npz',V=v,F=f.astype(np.int32),M=np.array(M,np.int16),UV=UV)
r=dict(status='optional visible-side skirt only, not measured retaining wall or support certification',lengthM=float(np.linalg.norm((R-L)[[0,2]])),widthM=.10,groundHits=len(low),groundSource='1573 previous modeled west ground triangles; not real surveyed terrain',heightRangeM=[float(np.min(y-low)),float(np.max(y-low))],triangles=len(f),closedComponents=1,positiveVolumeM3=float(vol),limitations=['Actual near side source images show stone retaining face, but dimensions/stone pattern unknown. This narrow fascia simply fills a small visible void between source-line based terrace and previous modeled surface. Use only if actual render shows floating edge.','No far bank wall built; actual map shore and water untouched. No navigation or outside-deck extension.','Material2 gray stone and material6 concrete from terrace report. Geometry does not modify previous ground; no Blender render.'])
(D/'optional-near-visible-stone-fascia-public.json').write_text(json.dumps(r,indent=2));print(r)
