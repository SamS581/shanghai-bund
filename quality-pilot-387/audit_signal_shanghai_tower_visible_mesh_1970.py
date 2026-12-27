"""Actual selected-scene raycast of the photographed Shanghai Tower upper
contour. Audit visible geometry, identify obsolete planar fragments before
replacing them; do not remove unrelated adjacent buildings."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
A=np.load(O/'east-training-triangulation-private.npz')['A'];C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];fit=np.load(O/'east-shanghai-tower-profile-fit-private.npz');q=fit['obs'];pr=fit['pred'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(p):return Vector((p[0],-p[2],p[1]))
counts=collections.Counter();details={}
for row in [53,77]:
 sel=q[:,0]==row;data=q[sel];ps=pr[sel]
 for (_,y,L,R),lr in zip(data,ps):
  for x in np.linspace(L+3,R-3,7):
   rr=np.array([(x+.5-600)/675,(y+.5-546)/675,1])@A
   hit,p,n,idx,obj,mt=s.ray_cast(deps,w(C[row]),w(rr).normalized(),distance=2100)
   if not hit:counts['missing']+=1;continue
   counts[obj.name]+=1
   details.setdefault(obj.name,[]).append({'r':row,'xy':[float(x),float(y)],'pointMap':[p.x,p.z,-p.y],'distance':(p-w(C[row])).length,'face':int(idx),'hiddenRender':obj.hide_render})
print('VISIBLE UPPER TOWER',counts,flush=True)
objects=[]
for name,c in counts.most_common():
 ob=bpy.data.objects.get(name)
 if not ob or ob.type!='MESH':continue
 q=np.array([ob.matrix_world@Vector(v) for v in ob.bound_box]);p=q[:,[0,2,1]];p[:,2]*=-1
 lo,hi=p.min(0),p.max(0)
 objects.append({'name':name,'hits':c,'boundsMap':[lo.tolist(),hi.tolist()],'materials':[m.name if m else None for m in ob.data.materials],'vertices':len(ob.data.vertices),'hideRender':ob.hide_render})
 # Export exact visible mesh positions in map frame for geometry silhouette;
 # keep private because scene mesh may incorporate source-derived surfaces.
 if c>4:
  P=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);P=P[:,[0,2,1]];P[:,2]*=-1
  safe=''.join(x for x in name if x.isalnum() or x in '-_')[:100]
  np.savez_compressed(O/f'tower-current-{safe}-private.npz',points=P)
(O/'east-visible-shanghai-tower-mesh-audit-public.json').write_text(json.dumps({'counts':dict(counts),'objects':objects,'limits':'Actual selected-scene raycast at prior training source silhouette; render visibility may differ from viewport if objects use hide flags.'},indent=2));(O/'east-visible-shanghai-tower-ray-details-private.json').write_text(json.dumps(details,indent=2))
