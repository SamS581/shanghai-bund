"""Read-only visibility diagnosis: distinguish incorrect lawn color from
actual occlusion by overgrown scene foreground. Do not remove real objects
based on this diagnostic alone."""
import bpy,numpy as np,json,collections
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();C=np.load(R/'northern-canopy-training-cameras-private.npz')['C'];P=np.load(R/'northern-grass-accepted-dusk-private.npz')['points'];rng=np.random.default_rng(2000);P=P[rng.choice(len(P),400,replace=False)];pub={}
for row in [52,53,54,55,56]:
 c=C[row];a=Vector((c[0],-c[2],c[1]));oc=collections.Counter();visible=0;details=[]
 for x,y,z in P:
  b=Vector((x,-z,y+.035));d=b-a;dist=d.length
  h,l,n,i,o,ma=s.ray_cast(deps,a,d.normalized(),distance=dist-.08)
  if h:
   nm=o.name;oc[nm]+=1;details.append({'sourcePoint':[float(x),float(y),float(z)],'hitObject':nm,'hitDistanceBeforePointM':float((b-l).length)})
  else:visible+=1
 pub[str(row)]={'sampled':len(P),'visible':visible,'occluderCounts':dict(oc.most_common(12))}
 (R/f'northern-grass-occlusion-{row}-private.json').write_text(json.dumps(details))
(R/'northern-grass-occlusion-public.json').write_text(json.dumps({'limits':'Actual scene ray occlusion of sampled source-confirmed grass points; not proof that occluding objects are incorrect.', 'samples':pub},indent=2));print(pub,flush=True)
