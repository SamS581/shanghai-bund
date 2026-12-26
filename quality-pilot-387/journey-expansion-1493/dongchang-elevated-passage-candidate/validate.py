"""Independent re-read of exported physical geometry and analytical local ray checks.
This is not an actual Blender validation or continuous whole-scene navigation.
"""
import numpy as np,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent/('engineering-profile-variant' if '--engineering-profile' in sys.argv else '');a=np.load(D/'centerline-private-reference.npz');j=json.load(open(D/'dongchang-passage-public.json'))
def mesh(name):
 z=np.load(D/name);v=z['vertices'];f=z['triangles'];m=z['material_ids'];e=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1);_,c=np.unique(e,axis=0,return_counts=True)
 assert np.all(c==2)
 area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
 assert (area>1e-8).all() and np.isfinite(v).all()
 return v,f,m,dict(triangles=len(f),closedUndirectedEdges=len(c),nondegenerateTriangles=int((area>1e-8).sum()))
def prepare(v,f,m,mat):
 fs=f[np.isin(m,mat)]; tri=v[fs].astype(float);A=tri[:,0,[0,2]];B=tri[:,1,[0,2]];C=tri[:,2,[0,2]]
 # Exclude vertical and downward faces, and projected degenerate ends.
 u=B-A;w=C-A;den=u[:,0]*w[:,1]-u[:,1]*w[:,0]
 # y normal = negative xz winding cross product.
 good=den<-1e-9
 a,b,c,d,y=A[good],u[good],w[good],den[good],tri[good,:,1]
 return a,b,c,d,y
def down(q,y0,geometry):
 a,b,c,d,ys=geometry;v=q-a;u=(v[:,0]*c[:,1]-v[:,1]*c[:,0])/d;w=(b[:,0]*v[:,1]-b[:,1]*v[:,0])/d
 hit=(u>=-1e-6)&(w>=-1e-6)&(u+w<=1+1e-6)
 val=ys[:,0]+u*(ys[:,1]-ys[:,0])+w*(ys[:,2]-ys[:,0]);hit&=val<=y0+1e-7
 return float(max(val[hit])) if hit.any() else None
v,f,m,stats=mesh('main-deck-mesh.npz')
q=a['xz'];h=a['Y'];s=a['station'];w=a['width'];dx=np.gradient(q,axis=0);dx/=np.linalg.norm(dx,axis=1)[:,None];n=np.column_stack([-dx[:,1],dx[:,0]])
g=prepare(v,f,m,[0,1,7]);rays=[]
for i in range(1,len(q)-1):
 for lateral in [-.25,0,.25]:
  p=q[i]+n[i]*w[i]*lateral; y=down(p,h[i]+.25,g)
  rays.append([float(s[i]),lateral,float(abs(y-h[i])) if y is not None else None])
errs=[r[-1]for r in rays if r[-1] is not None]
st,fst,mst,st_stats=mesh('stair-1168223632-candidate.npz');stGeom=prepare(st,fst,mst,[11])
stair=a['stairXZ'];ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(stair,axis=0),axis=1))]
r=j['stairs'];cur=r['candidateDeckEdgeDistanceAlongMappedStairM']-.35;y=j['frame']['groundDatumYInferred']+r['assumedRiseM'];risers=r['assumedRisers'];riser=r['riserM'];land=r['approxRestLandingLengthsM'];blocks=[]
def push(length,level):
 global cur
 blocks.append((cur,cur+length,level));cur+=length
push(land[0],y)
for i,count in enumerate([risers//3,risers//3,risers-2*(risers//3)]):
 for k in range(count):
  y-=riser;push(r['treadDepthM'],y)
 push(land[i+1],y)
stairerrs=[]
for x,z,h0 in blocks:
 for p0 in [.2,.5,.8]:
  t=x+(z-x)*p0;u=np.array([np.interp(t,ss,stair[:,k])for k in (0,1)])
  yy=down(u,h0+.08,stGeom)
  stairerrs.append(None if yy is None else abs(yy-h0))
_,_,_,b_stats=mesh('north-footway-separate-unselected.npz')
res={'main':stats,'stairs':st_stats,'unselectedNorthBranch':b_stats,'mainLocalSurfaceRaySamples':len(rays),'mainSurfaceHits':len(errs),'mainSurfaceHitMaxElevationErrorM':max(errs),'mainSurfaceHitMedianErrorM':float(np.median(errs)),'misses':[r for r in rays if r[-1] is None],
 'stairTreadCenterlineRaySamples':len(stairerrs),'stairTreadCenterlineHits':sum(x is not None for x in stairerrs),'stairHitMaxElevationErrorM':max(x for x in stairerrs if x is not None),'stairTreadBlockCount':len(blocks),'limits':'Rays from prescribed local surface to exported geometry only; no actual scene, surrounding structures, route authorization, stairs accessibility or real-world measured validation.'}
(D/'validation-public.json').write_text(json.dumps(res,indent=2));print(res)
