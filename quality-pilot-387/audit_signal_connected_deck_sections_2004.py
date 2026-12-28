"""Read-only physical floor audit along connected calibrated camera route.
Measure visible deck and underlying navigation floor; produce local plane
hypotheses and coverage for a future multi-tile source reconstruction."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];P=C[:,[0,2,1]]*[1,-1,1]
scene=bpy.context.scene;scene.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();target='1792 connected graded photographic-pattern stone deck';sections=[];audit=[]
for i in range(5,len(P)-3,6):
 center=P[i,:2];f=P[min(i+3,len(P)-1),:2]-P[max(i-3,0),:2];f=f/np.linalg.norm(f);u=np.array([-f[1],f[0]])
 offsets=[];seen=[];hidden=[]
 for along in np.linspace(-7,7,15):
  for side in np.linspace(-4.5,4.5,11):
   xy=center+along*f+side*u;pos=Vector((xy[0],xy[1],P[i,2]+4));a=None;b=None
   for _ in range(40):
    hit,l,n,ix,o,m=scene.ray_cast(deps,pos,Vector((0,0,-1)),distance=18)
    if not hit:break
    if n.z>.55:
     if a is None and o.name==target:a=l.z
     if b is None and any(k in o.name.lower() for k in ('upper path','upper promenade','upper deck','promenade paving')):b=l.z
    if a is not None and b is not None:break
    pos=l+Vector((0,0,-.015))
   offsets.append([along,side]);seen.append(np.nan if a is None else a);hidden.append(np.nan if b is None else b)
 X=np.array(offsets);Z=np.array(seen);H=np.array(hidden);good=np.isfinite(Z);both=good&np.isfinite(H)
 rec=dict(row=int(i),center=center.tolist(),forward=f.tolist(),side=u.tolist(),visibleHits=int(good.sum()),hiddenHits=int(np.isfinite(H).sum()),jointHits=int(both.sum()),sampleCount=len(X))
 if good.sum()>=40:
  A=np.c_[X[good],np.ones(good.sum())];p=np.linalg.lstsq(A,Z[good],rcond=None)[0];res=np.abs(A@p-Z[good]);keep=res<max(.04,np.median(res)*3);p=np.linalg.lstsq(A[keep],Z[good][keep],rcond=None)[0];rec['visiblePlane']=p.tolist();rec['fitMedianResidualM']=float(np.median(abs(A@p-Z[good])));rec['fitSpanM']=np.ptp(X[good],axis=0).tolist()
 if both.sum():rec['visibleAboveHiddenMedianM']=float(np.median(Z[both]-H[both]));rec['visibleAboveHiddenP90M']=float(np.percentile(Z[both]-H[both],90))
 sections.append(rec);audit.append(dict(row=i,offsets=X.tolist(),visible=[None if not np.isfinite(x) else float(x) for x in Z],hidden=[None if not np.isfinite(x) else float(x) for x in H]));print({k:v for k,v in rec.items() if k not in ('center','forward','side','visiblePlane')},flush=True)
(R/'connected-deck-section-audit-private.json').write_text(json.dumps(dict(sections=sections,audit=audit,limits='Actual physical ray heights, not source-surveyed elevations. For photogrammetric plane comparison.'),indent=2))
