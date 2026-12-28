"""Close the verified sky gap with public mapped land and riverbank geometry.
Preserve existing walking mesh; new static scenery outside active route only.
Ground elevation is an inferred seam blend, not surveyed. No water added."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'mapped-gap-trimmed-plan-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();results={}
 for key,name,matname in [('land','2004 mapped scenic gap promenade closure','1651 mapped footway stone backing'),('wall','2004 mapped scenic gap bank closure','1691 inferred submerged-bank vertical backing')]:
  vertices=np.array(D[key+'Vertices']);faces=D[key+'Faces'];V=[];F=[];skipped=0
  for f in faces:
   P=vertices[f];c=P.mean(0)
   if key=='land':
    # Reject overlap with actual upper path or already-covered terrain near the
    # desired height; retain only missed cells or a bounded raised seam.
    loc=Vector((c[0],c[1],c[2]+2));ok,p,n,idx,obj,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=4)
    if ok and ('upper path scoped' in obj.name.lower() or (n.z>.5 and p.z>=c[2]-.035)):
     skipped+=1;continue
    P[:,2]+=.012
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
  obj.pass_index=8 if key=='land'else 9;results[key]={'faces':len(F),'overlapsSkipped':skipped,'bounds':[a.min(0).tolist(),a.max(0).tolist()]}
 return dict(results=results,landSourceRays=D['landRayCount'],bankSourceRays=D['bankRayCount'],limits=D['limits'])
