"""Identify the old SWFC physical lower and measured upper mesh components
in the selected scene; actual source training rays and no reserved colors."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';A=np.load(O/'east-training-triangulation-private.npz')['A'];C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];D=np.load(O/'east-swfc-design-fit-private.npz');S=D['sides'];p=D['outer'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(p):return Vector((p[0],-p[2],p[1]))
counts=collections.Counter();details={}
for row in [53,77]:
 for _,y,L,R in S[S[:,0]==row]:
  if y<345:continue
  for x in np.linspace(L+2,R-2,7):
   rr=np.array([(x+.5-600)/675,(y+.5-546)/675,1])@A
   hit,pt,n,idx,obj,mt=s.ray_cast(deps,w(C[row]),w(rr).normalized(),distance=2300)
   if hit:counts[obj.name]+=1;details.setdefault(obj.name,[]).append([pt.x,pt.z,-pt.y])
   else:counts['missing']+=1
print('SWFC VISIBLE',counts)
objs=[]
for ob in s.objects:
 if ob.type!='MESH' or ob.hide_render:continue
 name=ob.name
 if not ('SWFC' in name or 'financial center' in name.lower() or 'world financial' in name.lower() or name in counts):continue
 q=np.array([ob.matrix_world@Vector(v)for v in ob.bound_box]);q=q[:,[0,2,1]];q[:,2]*=-1
 objs.append({'name':name,'boundsMap':[q.min(0).tolist(),q.max(0).tolist()],'vertices':len(ob.data.vertices),'materials':[m.name if m else None for m in ob.data.materials],'rayHits':counts[name]})
 if name!='measured upperLandmarks':
  P=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);P=P[:,[0,2,1]];P[:,2]*=-1
  safe=''.join(x for x in name if x.isalnum()or x in '-_')[:100];np.savez_compressed(O/f'swfc-current-{safe}-private.npz',points=P)
(O/'east-swfc-current-mesh-audit-public.json').write_text(json.dumps({'objects':objs,'rayHits':dict(counts),'limits':'Actual selected mesh raycast; source center not a surveyed absolute landmark.'},indent=2));print(objs)
