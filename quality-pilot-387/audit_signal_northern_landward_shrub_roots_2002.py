"""Check actual physical support under triangulated shrub centers and
existing shrub mesh. No unsupported roots or scene modifications."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();Q=np.load(R/'northern-lawn-landward-support-private.npz');h=float(Q['height']);T=json.loads((R/'northern-landward-shrub-tracks-private.json').read_text())['tracks'];out=[]
for idx,r in enumerate(T):
 x,y,z=r['point'];pts=[]
 for dx,dz in [(0,0),(.35,0),(-.35,0),(0,.35),(0,-.35)]:
  loc=Vector((x+dx,-z-dz,h+2))
  for j in range(30):
   hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
   if not hit:break
   if o.type=='MESH' and 0<=i<len(o.data.polygons):
    mi=o.data.polygons[i].material_index;m=o.data.materials[mi]if mi<len(o.data.materials)else None
    if m and n.z>.7 and any(k in o.name.lower()for k in ('terrain','ground','grass','lawn','deck','landscape','plaza','paving','verge','stone'))and not any(k in o.name.lower()for k in ('leaf','crown','guard','tree','visitor','bench')):
     pts.append({'height':float(l.z),'object':o.name,'material':m.name});break
   loc=l+Vector((0,0,-.025))
 out.append({'track':idx,'sourceViews':r['views'],'sourceHeightAboveTurfM':r['heightAboveExistingTurfM'],'groundHits':pts,'within0.2mOfExistingLawnPlane':sum(abs(v['height']-h)<.2 for v in pts)})
(R/'northern-landward-shrub-root-audit-private.json').write_text(json.dumps(out,indent=2));pub={'tracks':len(out),'tracksWith4Of5RootSupport':sum(v['within0.2mOfExistingLawnPlane']>=4 for v in out),'perTrackSupportCounts':[v['within0.2mOfExistingLawnPlane']for v in out],'groundMaterialCounts':{str(j):[r['material']for r in v['groundHits']]for j,v in enumerate(out)}}
(R/'northern-landward-shrub-root-audit-public.json').write_text(json.dumps(pub,indent=2));print(pub,flush=True)
