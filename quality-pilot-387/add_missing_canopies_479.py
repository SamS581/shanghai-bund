"""Add measured canopy envelope candidates, constrained behind the existing
planted border and rejected if inferred trunk lands inside a mapped building
or modeled carriageway. Shared CC0 tree, not fabricated measured branch geometry."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'missing-canopies-479-fit.json'));co=bpy.data.collections['shared mature CC0 botanical geometry 475'];src=next(o for o in co.objects if o.type=='MESH');bb=np.asarray([list(a) for a in src.bound_box]);extent=bb.max(0)-bb.min(0)
# Vertical hit of actual physical building footprints or road surface.
obs=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith(('solid building ','landmark ','solid east context','solid north context','solid south context','mapped road west/east carriageways'))];V=[];F=[];names=[];n=0
for o in obs:
 m=o.data;m.calc_loop_triangles();v=np.asarray([o.matrix_world@x.co for x in m.vertices]);f=np.empty(len(m.loop_triangles)*3,'i4');m.loop_triangles.foreach_get('vertices',f);f=f.reshape(-1,3);V.extend(v.tolist());F.extend((f+n).tolist());names.extend([o.name]*len(f));n+=len(v)
bvh=BVHTree.FromPolygons(V,F,all_triangles=True);del V,F
rows=[];skip=[]
for i,q in enumerate(D['newTrees']):
 x,y,z=q['centerM'];hit,_,face,dist=bvh.ray_cast(Vector((x,-z,280)),Vector((0,0,-1)),290.)
 if hit is not None and hit.z>=y-.6:
  skip.append({**q,'reason':'inferred trunk overlaps '+names[face]});continue
 r=q['radiusM'];h=q['heightM'];o=bpy.data.objects.new(f'cross-supported new canopy analogue 479-{i:02d}',None);bpy.context.collection.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=co;o.location=(x,-z,y);o.scale=(2*r/extent[0],2*r/extent[1],h/extent[2]);o.rotation_euler.z=math.radians((i*137.5)%360);rows.append(q)
rep={'added':len(rows),'rejected':len(skip),'newTrees':rows,'rejectedTrees':skip,'limits':'Canopy envelope supported by reserved maps; trunk center inferred; building/carriageway intrusion rejected. Actual whole-photo comparison required.'};(p/'missing-canopies-479-scene-report.json').write_text(json.dumps(rep,indent=2));print({'added':len(rows),'rejected':len(skip),'rejectionReasons':[q['reason'] for q in skip]},flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-479-new-canopies-candidate.blend'))
