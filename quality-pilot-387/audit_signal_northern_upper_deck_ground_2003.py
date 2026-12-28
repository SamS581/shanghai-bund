"""Read-only current physical ground below measured source upper deck and
actual stair guard endpoints. Preserve all real/stair/river guards and
navigation; assess supported extension only."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-landward-upper-deck-source-support-private.npz');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();P=Q['points'];rng=np.random.default_rng(2003);P=P[rng.choice(len(P),min(400,len(P)),replace=False)];out=[]
for x,h,z in P:
 loc=Vector((x,-z,h+1))
 for j in range(30):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
  if not hit:break
  if n.z>.65 and o.type=='MESH' and 0<=i<len(o.data.polygons):
   j=o.data.polygons[i].material_index;m=o.data.materials[j] if j<len(o.data.materials)else None
   if m and any(k in o.name.lower()for k in ('ground','terrain','plaza','deck','upper path','promenade','paving','stair','walk','stone','grass','lawn','terrace'))and not any(k in o.name.lower()for k in ('rail','guard','visitor','leaf','tree','bench','cart')):
    out.append({'point':[float(x),float(h),float(z)],'actualHeight':float(l.z),'deltaM':float(l.z-h),'object':o.name,'material':m.name});break
  loc=l+Vector((0,0,-.025))
q=[x for x in out if x['deltaM']<-1.3];pub={'limits':'Source-grid approximate upper deck, actual current ground ray surfaces, no scene modification. Height mismatch alone does not authorize covering real stair voids.','tested':len(P),'supportedGroundHits':len(out),'within30cm':sum(abs(x['deltaM'])<.30 for x in out),'lowerThan1_3m':len(q),'medianHeightDeltaM':float(np.median([x['deltaM']for x in out])),'lowerMaterialCounts':dict(collections.Counter(x['material']for x in q))}
(R/'northern-landward-upper-deck-ground-audit-private.json').write_text(json.dumps(out));(R/'northern-landward-upper-deck-ground-audit-public.json').write_text(json.dumps(pub,indent=2));print(pub,flush=True)
