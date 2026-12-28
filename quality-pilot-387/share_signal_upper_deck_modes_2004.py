"""Transfer exact source-backed new upper landward deck to other physical
lighting modes; confirm lower support below each sampled top face before
append. No route or guard changes."""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();name='2003 source-supported raised upper promenade extension';stone=bpy.data.materials['1718 inferred warm-neutral bounded retaining support']
with bpy.data.libraries.load(str(R/'signal-dusk-upper-deck-extension-2003-trial.blend'),link=False)as(src,dst):
 assert name in src.objects;dst.objects=[name]
o=dst.objects[0];m=o.data;P=np.array([list(o.matrix_world@p.center)for p in m.polygons if p.material_index==0]);rng=np.random.default_rng(2004);P=P[rng.choice(len(P),min(60,len(P)),replace=False)];good=0
for x,y,z in P:
 loc=Vector((x,y,z+.6))
 for _ in range(30):
  hit,l,n,i,ob,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=9)
  if not hit:break
  if ob.type=='MESH'and n.z>.65 and 0<=i<len(ob.data.polygons):
   j=ob.data.polygons[i].material_index;mat=ob.data.materials[j]if j<len(ob.data.materials)else None
   if mat and l.z<z-1.3 and any(k in mat.name for k in ('inferred local pale plaza backing','lower stone and city land','mapped footway stone backing')):good+=1;break
  loc=l+Vector((0,0,-.025))
assert good==len(P),(good,len(P));s.collection.objects.link(o);m.materials[1]=stone
rep={'mode':mode,'actualLowerSupportSamples':len(P),'matches':good};(R/f'northern-upper-deck-extension-{mode}-support-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-upper-deck-extension-2003-trial.blend'),compress=False)
