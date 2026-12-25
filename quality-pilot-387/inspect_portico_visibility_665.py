"""Actual scene ray diagnostics at measured column/recess center locations,
not a claim about the corresponding real building. Test physical occlusion."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));C=np.array(r['centerXZ']);a=np.deg2rad(r['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);sp=r['equalColumnSpacingM']
# Architectural BVH ignoring route-side trees so we identify facade blockers.
from mathutils.bvhtree import BVHTree
V=[];F=[];ids=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not o.name.startswith('landmark 178407325 part '):continue
 me=o.data;me.calc_loop_triangles();v=np.array([o.matrix_world@q.co for q in me.vertices]);off=len(V);V.extend(v.tolist());f=np.array([q.vertices[:] for q in me.loop_triangles]);F.extend((f+off).tolist());ids.extend([o.name]*len(f))
bvh=BVHTree.FromPolygons(V,F,all_triangles=True);rows=[]
for station,z in [('near145',145),('near220',220)]:
 origin=Vector((22,-z,2.0))
 for nn in [-sp,-sp/2,0,sp/2,sp]:
  for y in [6.,10.,14.]:
   X=C+N*nn;target=Vector((X[0],-X[1],y));d=(target-origin).normalized();loc,nor,idx,dist=bvh.ray_cast(origin,d,300)
   if loc is None:continue
   e=(np.array([loc.x,-loc.y])-C)@E;rows.append(dict(station=station,alongM=float(nn),heightM=y,hit=ids[idx],hitEastM=float(e)))
(p/'hsbc-front-646/portico-visibility-665-private.json').write_text(json.dumps(rows,indent=2));print(rows)
