"""Share trained-source selected local terrain and tree geometry across day
and night using identical physical transforms and leaf pigment palette.
Check actual lower terrain supports before appending new lawn patch."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();P=np.load(R/'northern-landward-lawn-infill-dusk-private.npz')['points'];rng=np.random.default_rng(2002);Q=P[rng.choice(len(P),min(60,len(P)),replace=False)]
good=0
for x,z,h in Q:
 loc=Vector((x,-z,h+.8))
 for _ in range(25):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=9)
  if not hit:break
  if o.type=='MESH' and 0<=i<len(o.data.polygons):
   j=o.data.polygons[i].material_index;m=o.data.materials[j] if j<len(o.data.materials)else None
   if m and n.z>.7 and 'lower stone and city land' in m.name and l.z<h-1.5:good+=1;break
  loc=l+Vector((0,0,-.025))
assert good==len(Q),(good,len(Q))
stone=bpy.data.materials['1718 inferred warm-neutral bounded retaining support'];name='2002 landward corroborated connected raised turf infill'
with bpy.data.libraries.load(str(R/'signal-dusk-landward-tree-refine-2002-trial.blend'),link=False)as(src,dst):
 assert name in src.objects;dst.objects=[name]
o=dst.objects[0];s.collection.objects.link(o);o.data.materials[1]=stone
(R/f'northern-landward-lawn-infill-{mode}-support-public.json').write_text(json.dumps({'groundSupportSamples':len(Q),'matchedSupport':good},indent=2));print(mode,good,flush=True)
runpy.run_path('quality-pilot-387/build_signal_northern_landward_tree_refine_2002.py',run_name='__main__')
