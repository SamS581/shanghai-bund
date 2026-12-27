"""Non-destructive exact 2D triangle-minus-rectangle clipping recipe.
Original per-loop attributes are retained via barycentric weights."""
from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent;J=P.parent
D=json.load(open(P/'stair-fit-public.json'));o=np.array(D['originXZ']);a=np.array(D['axisSouthXZ']);n=np.array(D['axisRiverXZ']);s0,s1,t0,t1=D['boundsVisualCandidate']
# Strict source-supported mouth; no invented cut upstream.
bounds=[s0,s1,t0,t1]
mesh=np.load(J/'signal-upper-path-geometry-1725/upper-path-triangles.npz');V,F,M=mesh['V'],mesh['F'],mesh['M'];XZ=V[:,[0,2]]-o;st=np.column_stack([XZ@a,XZ@n]);tri=V[F];stf=st[F]
def half(poly,coords,normal,d,keep_inside):
 # polygon points are barycentric weights of original source triangle, preserving 3D+UV.
 if not len(poly):return []
 out=[]
 prev=poly[-1];dist=float((prev@coords)@normal-d);in0=(dist<=1e-10) if keep_inside else (dist>=-1e-10)
 for cur in poly:
  d2=float((cur@coords)@normal-d);in1=(d2<=1e-10) if keep_inside else(d2>=-1e-10)
  if in0!=in1:
   den=dist-d2
   if abs(den)>1e-15:out.append(prev+(cur-prev)*(dist/den))
  if in1:out.append(cur)
  prev,dist,in0=cur,d2,in1
 return out
def triangulate(poly):
 return [np.array([poly[0],poly[j],poly[j+1]])for j in range(1,len(poly)-1)]if len(poly)>=3 else []
def area_xyz(q):return np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))*.5
def area_st(q):return abs(np.cross(q[1]-q[0],q[2]-q[0]))*.5
planes=[(np.array([-1.,0.]),-s0),(np.array([1.,0.]),s1),(np.array([0.,-1.]),-t0),(np.array([0.,1.]),t1)]
sources=[];bary=[];removed=0.;kept=0.;unchanged=0;changed=0;fully=0;residual=0.;proj_area=0.;poly=[]
for j,(xyz,coords) in enumerate(zip(tri,stf)):
 # Mesh may include vertical wall triangles; their projected area is zero but clipped
 # only within exact rectangle.
 if coords[:,0].max()<s0 or coords[:,0].min()>s1 or coords[:,1].max()<t0 or coords[:,1].min()>t1:
  sources.append(j);bary.append(np.eye(3));kept+=area_xyz(xyz);unchanged+=1;continue
 p=list(np.eye(3));pieces=[]
 for normal,d in planes:
  # nonoverlapping exterior partition; sequential peeling.
  ext=half(p,coords,normal,d,False);p=half(p,coords,normal,d,True);pieces+=triangulate(ext)
  if not p:break
 inside=triangulate(p)
 ar=sum(area_st(b@coords)for b in inside)
 # No positive-area intersection: preserve original face exactly, including attributes.
 if ar<1e-10 and sum(area_xyz(b@xyz)for b in inside)<1e-10:
  sources.append(j);bary.append(np.eye(3));kept+=area_xyz(xyz);unchanged+=1;continue
 changed+=1;cnt=0
 for b in pieces:
  ar3=area_xyz(b@xyz)
  if ar3<1e-10:continue
  sources.append(j);bary.append(b);kept+=ar3;cnt+=1
 if not cnt:fully+=1
 removed+=sum(area_xyz(b@xyz)for b in inside)
 proj_area+=ar
source=np.array(sources,np.int32);bary=np.array(bary,np.float64);Vout=np.einsum('fij,fjk->fik',bary,tri[source]);Aall=sum(area_xyz(v)for v in tri)
assert abs(Aall-kept-removed)<1e-5
assert np.max(abs(bary.sum(2)-1))<1e-10 and bary.min()>-1e-8
# Every unaffected triangle uses identity barycentrics, material index exact.
material=M[source]
np.savez_compressed(P/'upper-path-cut-barycentric-recipe.npz',sourceTriangle=source,barycentric=bary,material=material,cutBounds=np.array(bounds))
# Continuous bypass width: union exact projected physical mesh; evaluate cross-sections
# on source-supported longitudinal interval. This is geometry, not certified navigation.
# Exact cross-section interval union at each station (sampled longitudinally).
selected=stf[(stf[:,:,0].max(1)>s0-1)&(stf[:,:,0].min(1)<s1+1)]
def intervals_at(s):
 v=selected[(selected[:,:,0].min(1)<=s)&(selected[:,:,0].max(1)>=s)]
 if len(v)==0:return []
 a0=v;a1=np.roll(v,-1,axis=1);den=a1[:,:,0]-a0[:,:,0]
 ok=(abs(den)>1e-10)&((s-a0[:,:,0])*(s-a1[:,:,0])<=0)
 with np.errstate(divide='ignore',invalid='ignore'):
  t=a0[:,:,1]+(s-a0[:,:,0])/den*(a1[:,:,1]-a0[:,:,1])
 low=np.where(ok,t,np.inf).min(1);high=np.where(ok,t,-np.inf).max(1)
 ints=sorted((float(l),float(h))for l,h in zip(low,high)if h-l>1e-9)
 merged=[]
 for l,h in ints:
  if merged and l<=merged[-1][1]+1e-6:merged[-1][1]=max(merged[-1][1],h)
  else:merged.append([l,h])
 return merged
sections=[];cut_width=[]
for s in np.linspace(s0+.03,s1-.03,100):
 original=intervals_at(s);left=[(l,min(h,t0))for l,h in original if l<t0];right=[(max(l,t1),h)for l,h in original if h>t1]
 lw=max([hi-lo for lo,hi in left]or[0.]);rw=max([hi-lo for lo,hi in right]or[0.])
 cut_width.append(sum(max(0.,min(h,t1)-max(l,t0))for l,h in original))
 sections.append([float(s),float(lw),float(rw),left+right])
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs=C[62:71,[0,2]]-o;cs=np.column_stack([cs@a,cs@n]);segments=np.concatenate([x+np.linspace(0,1,1000)[:,None]*(y-x)for x,y in zip(cs[:-1],cs[1:])]);d=np.maximum(np.maximum([s0,t0]-segments,segments-[s1,t1]),0);route_dist=float(np.linalg.norm(d,axis=1).min())
r={'boundST':bounds,'rectangleAreaM2':(s1-s0)*(t1-t0),'oldTriCount':len(F),'unchangedTriCount':unchanged,'affectedOldTriCount':changed,'fullyRemovedTriCount':fully,'replacementTriCount':len(source)-unchanged,'totalAfterTriCount':len(source),'originalSurfaceAreaM2':Aall,'removedSurfaceAreaM2':removed,'removedProjectedTriangleAreaM2':proj_area,'uniqueRemovedProjectedAreaM2':float(np.mean(cut_width)*(s1-s0)),'areaConservationResidual':abs(Aall-kept-removed),'leftBypassWidthMinMedianMaxM':np.percentile([x[1] for x in sections],[0,50,100]).tolist(),'rightBypassWidthMinMedianMaxM':np.percentile([x[2] for x in sections],[0,50,100]).tolist(),'sourceCenterlineIntersectsCut':route_dist<1e-6,'sourceCenterlineDistanceToCutM':route_dist,'limits':'Current represented upper mesh only, exact source-supported rectangle. Existing scene may have other geometry filling below; no navigation certification. Barycentric recipe maps each kept/cut triangle vertices to exact original triangle and interpolates every per-corner UV. Actual Blender original mesh n-gons must use matching exported loop-triangle indices. Cut only object 1656 upper path scoped to fitted landward edge, preserve every other object unchanged.'}
(P/'cut-audit-public.json').write_text(json.dumps(r,indent=2));(P/'cut-cross-sections-public.json').write_text(json.dumps(sections,indent=2));print(json.dumps(r,indent=2))
