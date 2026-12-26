"""Actual triangle sanity/overlap checks and private photo overlay; no Blender."""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;J=D.parent
g=json.load(open(D/'raised-terrace-rail-and-landing-public.json'));a=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=a['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def project(P,i):
 q=P-C[i];dep=q@f;return np.column_stack([449.5+600*q@r/dep,449.5-600*q@u/dep]),dep
def load(path):
 a=np.load(path);v=a['V'] if 'V'in a.files else a['vertices'];f=a['F'] if 'F'in a.files else a['triangles'];return v.astype(float),f
def ray(T,Q,expected=None):
 # Real top/bottom triangles, planar barycentric with projected intersections;
 # nearest expected support if multiple. Return all hit heights for each XZ.
 XZ=T[:,:,[0,2]];C=XZ.mean(1);rad=np.linalg.norm(XZ-C[:,None],axis=2).max();near=cKDTree(C).query_ball_point(Q,rad+1e-5);allOut=[]
 for x,ns in zip(Q,near):
  if not ns:allOut.append([]);continue
  P=XZ[ns];t0=T[ns];A=P[:,1]-P[:,0];B=P[:,2]-P[:,0];d=x-P[:,0];den=A[:,0]*B[:,1]-A[:,1]*B[:,0];ok=np.abs(den)>1e-9
  den=np.where(ok,den,1);s=(d[:,0]*B[:,1]-d[:,1]*B[:,0])/den;v=(A[:,0]*d[:,1]-A[:,1]*d[:,0])/den
  ok&=(s>=-1e-5)&(v>=-1e-5)&(s+v<=1+1e-5)
  y=t0[:,0,1]+s*(t0[:,1,1]-t0[:,0,1])+v*(t0[:,2,1]-t0[:,0,1])
  allOut.append(y[ok].tolist())
 return allOut
def check_mesh(path):
 v,f=load(path);ed=np.r_[f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]];key=np.ravel_multi_index((np.minimum(ed[:,0],ed[:,1]),np.maximum(ed[:,0],ed[:,1])),(len(v),len(v)));_,ids,counts=np.unique(key,return_inverse=True,return_counts=True);cancel=np.bincount(ids,weights=np.where(ed[:,0]<ed[:,1],1,-1));T=v[f];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);return dict(triangles=len(f),finite=bool(np.isfinite(v).all()),undirectedAllTwo=bool((counts==2).all()),directedCancellation=bool((cancel==0).all()),minimumDoubleArea=float(np.linalg.norm(n,axis=1).min()),upwardTopTriangles=int((n[:,1]>.001).sum()))
files=['raised-far-guard-unselected.npz','raised-far-curb-unselected.npz','raised-near-guard-unselected.npz','raised-landing-strip-unselected.npz','separate-stair-side-inclined-rail-unselected.npz']
checks={k:check_mesh(D/k)for k in files};assert all(x['finite'] and x['undirectedAllTwo'] and x['directedCancellation']for x in checks.values())
# Floor support grid from actual four corner envelope, independent triangle ray.
q=np.array(g['landing']['floorBoundaryXYZ']);a0,b,c,d=q;s=np.linspace(.02,.98,65);t=np.linspace(.04,.96,15);Q=[];Y=[]
for i in s:
 for j in t:
  p0=(1-i)*a0+i*b;p1=(1-i)*d+i*c;P=(1-j)*p0+j*p1;Q.append(P[[0,2]]);Y.append(P[1])
Q=np.array(Q);Y=np.array(Y)
v,f0=load(D/files[3]);T=v[f0];up=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])[:,1];assert (up>0).sum()==2
ys=ray(T[up>0],Q);errs=np.array([abs(max(h)-y) if h else np.inf for h,y in zip(ys,Y)])
assert np.isfinite(errs).all() and errs.max()<.005
# Overlap with saved surface NPZs; excludes actual Blender unknown meshes.
surf=['west-full-ground-hires-1573/full-west-ground-mesh-private.npz','signal-outer-deck-1690/outer-deck-visual-candidate-private.npz','signal-plaza-paving-bands-candidate/continuous-plaza-geometry-v1-private.npz','signal-lower-terrace-1605/lower-terrace-mesh-private.npz','signal-expanded-plane-1627/candidate-plane-mesh-private.npz','signal-local-grade-candidate/local-grade-geometry-v1-private.npz','signal-local-grade-candidate/upper-stair-visible-geometry-v1-private.npz']
overlap={}
for ref in surf:
 path=J/ref
 if not path.exists():continue
 v,idx=load(path);T=v[idx];XZ=T[:,:,[0,2]];lo=Q.min(0)-.15;hi=Q.max(0)+.15;ok=(XZ.max(1)>=lo).all(1)&(XZ.min(1)<=hi).all(1);T=T[ok]
 if not len(T):overlap[ref]={'projectedSamplesHit':0};continue
 ys=ray(T,Q);hit=np.array([bool(x)for x in ys]);top=np.array([max(x) if x else np.nan for x in ys]);d0=top-Y
 overlap[ref]=dict(projectedSamplesHit=int(hit.sum()),aboveNewFloor=int(np.sum(d0>.015)),within2cm=int(np.sum(abs(d0)<.02)),medianDeltaYIfHitM=float(np.nanmedian(d0))if hit.any()else None,minMaxDeltaIfHitM=[float(np.nanmin(d0)),float(np.nanmax(d0))]if hit.any()else None)
# Ground clearance geometry check: far/near supporting line at path stations
# optional curb lies at far visual boundary; its lower surface + floor should
# abut. Verify station sampling inside deck footprint, no new walk clearance.
report=dict(status='geometry-only triangle audit of current candidate; no actual Blender scene collision or accessibility',
 meshChecks=checks,physicalFloorRays=dict(samples=len(Q),supported=len(Q),maxErrorM=float(errs.max()),p95ErrorM=float(np.percentile(errs,95))),
 priorAvailableSurfaceOverlap=overlap,
 existingSceneObjectCandidatesFromSourceScripts={
  '1651 retaining edges and inferred non-notch guard':'Combined earlier retaining/rail mesh; inspect local above-deck material IDs1/2 only. Previous 1692 clipping only 7.77m outer span, not new raised inland footprint. DO NOT hide globally.',
  'actual west land underlying existing promenade':'Possible generic terrain, clip only cells actually occluding raised floor or visible stairs, not global underlying land.',
  '1606 lower-terrace supported patches':'Preserve if below new elevated floor, no automatic cut.',
  '1608 inferred local lower stone cell':'Same; clip only overlapping above candidate surface after actual ray test.',
  '1626 inferred near-hull visibility skirt':'Same; may be legacy broad filler.',
  '1690 limited mapped outer deck extension':'Retain. Prior separate bank-aligned 7.77m stretch lies outside new footprint; no weld.',
  '1690 source-fit east bank rail 7.77m':'Retain; independent old bank segment, no overlap expected.',
  '1690 inferred shallow stone curb 7.77m':'Retain.'},
 sceneLimit='Exact current .blend object geometries not exported for local shore; available prior NPZ ray checks only. Native night export1695 is east skyline only, not local guard/ground. Parent should inspect current raycaster and scoped bmesh if needed.')
(D/'raised-terrace-sanity-public.json').write_text(json.dumps(report,indent=2))
# Private source-image diagnostic. Lines overlay, not actual render.
colors={'far rail':(255,70,60),'near rail':(50,235,255),'floor':(80,255,110),'separate incline':(255,190,25)}
out=Image.new('RGB',(1800,700),'white')
for k,i in enumerate([65,66,67,68]):
 im=Image.open(D/f'source{i}-east-photo-private.jpg').convert('RGB');dr=ImageDraw.Draw(im)
 for name,col in colors.items():
  if name=='far rail':
   x=np.array(g['farRail']['chosenEndpointsXZ']);Y0=g['farRail']['topY'];P=np.column_stack([x[:,0],np.full(2,Y0),x[:,1]])
  elif name=='near rail':
   x=np.array(g['nearRail']['chosenEndpointsXZ']);Y0=g['nearRail']['topY'];P=np.column_stack([x[:,0],np.full(2,Y0),x[:,1]])
  elif name=='floor':P=np.r_[q,q[:1]]
  else:P=np.array([g['separateStairSide']['lowerTopXYZ'],g['separateStairSide']['upperTopXYZ']])
  xy,z=project(P,i)
  if np.all(z>0):dr.line([tuple(x)for x in xy],fill=col,width=3)
 im=im.crop((0,550,900,900));dr=ImageDraw.Draw(im);dr.text((10,10),f'SOURCE {i} ({"RESERVE" if i==65 else "TRAIN"}) - projected candidate, NOT render',fill='white',stroke_width=2,stroke_fill='black')
 for l,(name,col)in enumerate(colors.items()):dr.text((10+190*l,30),name,fill=col,stroke_width=1,stroke_fill='black')
 out.paste(im,((k%2)*900,(k//2)*350))
out.save(D/'raised-terrace-projection-overlay-private.jpg',quality=93)
print(json.dumps(report,indent=2))
