"""Share exact selected raised lawn mesh across physical lighting modes.
Validate preexisting actual ground support and rebind corresponding stone
material. No terrain changes."""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();P=np.load(R/'northern-lawn-extension-dusk-private.npz')['points'];rng=np.random.default_rng(2001);Q=P[rng.choice(len(P),min(80,len(P)),replace=False)]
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
stone=bpy.data.materials['1718 inferred warm-neutral bounded retaining support'];name='2001 source-constrained connected raised lawn extension'
with bpy.data.libraries.load(str(R/'signal-dusk-northern-lawn-extension-2001-trial.blend'),link=False)as(src,dst):
 assert name in src.objects;dst.objects=[name]
o=dst.objects[0];s.collection.objects.link(o);m=o.data;m.materials[1]=stone
v=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',v);l=np.empty(len(m.loops),np.int32);m.loops.foreach_get('vertex_index',l);mi=np.empty(len(m.polygons),np.int32);m.polygons.foreach_get('material_index',mi);M=np.array(o.matrix_world,np.float64)
rep={'mode':mode,'groundSupportSamples':len(Q),'matchedSupport':good,'meshMaterialTransformSHA256':hashlib.sha256(v.tobytes()+l.tobytes()+mi.tobytes()+M.tobytes()).hexdigest(),'vertices':len(m.vertices),'faces':len(m.polygons)}
(R/f'northern-lawn-extension-{mode}-geometry-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-northern-lawn-extension-2001-trial.blend'),compress=False)
