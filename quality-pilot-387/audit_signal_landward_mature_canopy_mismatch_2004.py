"""Read-only actual ray audit of mature landward canopy mismatch against
existing training vegetation/neutral masks. Only visible geometry, distinguish
false canopy occlusion from missing canopy, source-neutral materials uncertain.
No reserve data used or scene changes."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];D=np.load(R/'northern-landward-vegetation-class-mask-private.npz');rows,masks=D['rows'],D['masks'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();w=lambda p:Vector((p[0],-p[2],p[1]));ret={};allFalse=collections.Counter();allMissing=collections.Counter()
for i,mask in zip(rows,masks):
 h,wid=mask.shape;false=collections.Counter();missing=collections.Counter();kind=collections.Counter();P=[]
 # Mature landward building/treetop region only: top-middle source frame;
 # exclude foreground paving/crowds and distant sky.
 for y in range(int(.09*h),int(.48*h),12):
  for x in range(int(.12*wid),int(.67*wid),12):
   c=int(mask[y,x]);
   if c not in (1,2):continue
   dir0=np.r_[[(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1]],1]@A;ray=w(dir0).normalized();hit,l,n,ix,o,ma=s.ray_cast(deps,w(C[i]),ray,distance=700)
   if not hit or o.type!='MESH' or ix<0 or ix>=len(o.data.polygons):continue
   mi=o.data.polygons[ix].material_index;m=o.data.materials[mi]if mi<len(o.data.materials)else None;name=(o.name+' '+(m.name if m else '')).lower();isveg=any(k in name for k in ('leaf','leaves','foliage','canopy','crown','branch','tree','autumn broadleaf','trunk')) and 'nonvegetation'not in name
   if isveg:
    kind['vegetationVisible']+=1
    if c==2:false[o.name]+=1;P.append([i,x,y,1,*(l.x,l.z,-l.y)])
    else:kind['vegetationAgrees']+=1
   elif c==1:missing[o.name]+=1;P.append([i,x,y,2,*(l.x,l.z,-l.y)])
 allFalse.update(false);allMissing.update(missing);ret[str(i)]={'counts':dict(kind),'falseVisibleCanopy':dict(false),'sourceVegetationMissing':dict(missing)};print(i,dict(kind),false.most_common(5),missing.most_common(5),flush=True)
print('aggregate false',allFalse.most_common(20),'missing',allMissing.most_common(20),flush=True);(R/'mature-landward-canopy-mismatch-private.json').write_text(json.dumps({'perView':ret,'falseVisibleCanopy':dict(allFalse),'sourceVegetationMissing':dict(allMissing)},indent=2))
