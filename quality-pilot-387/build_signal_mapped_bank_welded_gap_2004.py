"""Close the verified sky gap with public mapped land and riverbank geometry.
Preserve existing walking mesh; new static scenery outside active route only.
Ground elevation is an inferred seam blend, not surveyed. No water added."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'mapped-gap-closure-plan-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();results={}
 for key,name,matname in [('land','2004 mapped scenic gap promenade closure','1651 mapped footway stone backing'),('wall','2004 mapped scenic gap bank closure','1691 inferred submerged-bank vertical backing')]:
  vertices=np.array(D[key+'Vertices']);faces=D[key+'Faces'];V=[];F=[];skipped=0;edgeAligned=0
  # Treat land-cell perimeter as a weld, not a floating overlapping shelf.
  # Only lower boundary vertices when an actual adjacent land surface exists.
  h={}
  if key=='land':
   edges=Counter()
   for f in faces:
    p=vertices[f]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
     edges[tuple(sorted((tuple(a[:2]),tuple(b[:2]))))]+=1
   boundary={v for edge,n in edges.items()if n==1 for v in edge}
   for p in vertices:
    xy=tuple(p[:2])
    if xy in h or xy not in boundary:continue
    loc=Vector((p[0],p[1],p[2]+2))
    for _ in range(20):
     ok,g,n,idx,obj,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=4)
     if not ok:break
     label=obj.name.lower()
     if n.z>.6 and any(k in label for k in ('upper path','mapped terrain','public bank','public northern','raised bank','bank ribbon','upper promenade','promenade paving')):
      if abs(g.z-p[2])<1.0:
       h[xy]=float(g.z)+.007;edgeAligned+=1
      break
     loc=g+Vector((0,0,-.013))
  for f in faces:
   P=vertices[f];c=P.mean(0)
   if key=='land':
    # Reject overlap with actual upper path or already-covered terrain near the
    # desired height; retain only missed cells or a bounded raised seam.
    loc=Vector((c[0],c[1],c[2]+2));ok,p,n,idx,obj,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=4)
    if ok and ('upper path scoped' in obj.name.lower() or (n.z>.5 and p.z>=c[2]-.035)):
     skipped+=1;continue
    P[:,2]+=.012
    for pp in P:
     if tuple(pp[:2]) in h:pp[2]=h[tuple(pp[:2])]
   else:
    # Existing backing ends at z=-5.56; actual missing sky rays cross down
    # to the water datum, so retain complete vertical closure. Slight inland
    # offset is built into the mapped plan to avoid duplicate exact surfaces.
    P=P.copy()
   o=len(V);V.extend(P.tolist());F.append(list(range(o,o+len(P))))
  assert len(F)>0
  mesh=bpy.data.meshes.new(name);mesh.from_pydata(V,[],F);mesh.update();obj=bpy.data.objects.new(name,mesh);s.collection.objects.link(obj)
  mat=bpy.data.materials.get(matname);assert mat is not None,matname;mesh.materials.append(mat)
  uv=mesh.uv_layers.new(name='physical repeat scale');a=np.array(V)
  for face in mesh.polygons:
   for li in face.loop_indices:
    p=a[mesh.loops[li].vertex_index]
    uv.data[li].uv=(float(p[0]/4),float(p[1]/4)if key=='land'else float(p[2]/4))
  obj.pass_index=8 if key=='land'else 9;results[key]={'faces':len(F),'overlapsSkipped':skipped,'boundaryVerticesAligned':edgeAligned,'bounds':[a.min(0).tolist(),a.max(0).tolist()]}
 return dict(results=results,landSourceRays=D['landRayCount'],bankSourceRays=D['bankRayCount'],limits=D['limits'])
