"""Audit actual candidate with render-hidden objects excluded from
viewport depsgraph, rather than stepping through them and possibly
skipping a coincident replacement floor. Direct candidate BVH control."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=Path.cwd()/'quality-pilot-387';src=(p/'render_petal_gallery_1595.py').read_text();exec(compile(src.split('keys=sys.argv')[0],'gallery_1595','exec'));O=D/'audit-1604';O.mkdir(exist_ok=True);axis=np.array(a['axisXZ']);Y=a['worldFloorY'];inn=a['inferred']['innerGlassRadiusM'];mean=a['inferred']['meanOuterRadiusM']
for i,ob0 in enumerate(objects):ob0.hide_render=i not in [0,1,2,3,4,5,6]
# Only candidate runtime, never save changed old scene.
hidden=[]
for ob in bpy.context.scene.objects:
 if ob.hide_render:
  try:ob.hide_set(True);hidden.append(ob.name)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
sel=G==0;v=np.unique(F[sel]);j=np.full(len(V),-1,'i4');j[v]=np.arange(len(v));vn=np.stack([V[v,0],-V[v,2],V[v,1]],1);bvh=BVHTree.FromPolygons(vn.tolist(),j[F[sel]].tolist(),all_triangles=True)
def first(pos,length):
 hit,pt,nn,idx,obj,_=s.ray_cast(dg,world(pos),Vector((0,0,-1)),distance=length)
 return obj.name if hit else 'no-hit'
def p(t,r,y):return [axis[0]+r*math.cos(t),y,axis[1]+r*math.sin(t)]
counts={};opaque={};under={};control=0;bad=[]
for i in range(72):
 t=(i+.5)*2*math.pi/72;r0=mean-.20*math.cos(24*t)
 for q in [.25,.5,.75]:
  r=inn+(r0-inn)*q;pos=p(t,r,Y+1.65);n=first(pos,2.);counts[n]=counts.get(n,0)+1;control+=int(bvh.ray_cast(world(pos),Vector((0,0,-1)),2)[0] is not None)
  if n!='1595 petal group 0':bad.append([i,q,n])
  n=first(p(t,r,Y-.075),1.);under[n]=under.get(n,0)+1
 if i%3==1:
  n=first(p(t,inn-.725,Y+1.65),2.);opaque[n]=opaque.get(n,0)+1
rep={'glassRayCount':216,'candidateMeshBvhControlHits':control,'actualViewportFilteredFloorHits':counts,'failedGlassRaySamples':bad,'opaqueFloorHits':opaque,'underGlassWithin1M':under,'renderHiddenObjectsExcludedFromViewportCount':len(hidden),'limits':'Actual candidate ray audit excluding render-hidden objects, not structural certification or user navigation proof. No edits saved.'};(O/'floor-audit-1604-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
