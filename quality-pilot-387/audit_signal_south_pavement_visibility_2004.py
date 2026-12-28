"""Read-only training-camera ray audit of actually visible candidate ground atlas.
Identify visibility and material mismatches before further color changes."""
import bpy,numpy as np,json
from pathlib import Path
from PIL import Image
from mathutils import Vector
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load(open(R/'south-native-pavement-atlas-private.json'));C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
center=np.array(D['center']);F=np.array(D['forward']);U=np.array(D['side']);plane=np.array(D['plane']);L=float(D['length']);W=float(D['width']);x0=float(D['startAlong']);mask=np.asarray(Image.open(R/'south-native-pavement-mask-private.png')).astype(float)/255
s=bpy.context.scene;s.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();H,N=mask.shape;out={}
for i in D['trainingRows']:
 cam=Vector(C[i][[0,2,1]]*[1,-1,1]);hits=Counter();visible=Counter()
 for y in range(3,H,11):
  for x in range(3,N,11):
   if mask[y,x]<.55:continue
   xy=center+(x0+(x+.5)/N*L)*F+((y+.5)/H-.5)*W*U;z=float((xy-center)@plane[:2]+plane[2]);p=Vector((xy[0],xy[1],z));delta=p-cam
   if delta.length<2 or delta.length>35:continue
   ok,q,n,idx,obj,mat=s.ray_cast(deps,cam,delta.normalized(),distance=delta.length+.15)
   if not ok:continue
   if obj.type!='MESH' or idx<0 or idx>=len(obj.data.polygons):continue
   k=obj.data.polygons[idx].material_index;m=obj.material_slots[k].material if k<len(obj.material_slots) else None
   label=(obj.name,m.name if m else 'none',str(tuple(n.type for n in m.node_tree.nodes if n.type in ('BSDF_PRINCIPLED','EMISSION')) if m and m.use_nodes else ()))
   hits[label]+=1
   if abs((q-p).length)<.15 and n.z>.55:visible[label]+=1
 out[i]={'hits':[list(k)+[v]for k,v in hits.most_common(20)],'visibleGround':[list(k)+[v]for k,v in visible.most_common(20)]}
 print('training row',i,'first-hit',sum(hits.values()),'actual ground',sum(visible.values()),'leading',visible.most_common(4),flush=True)
(R/'south-native-pavement-visibility-audit-private.json').write_text(json.dumps(out,indent=2))
