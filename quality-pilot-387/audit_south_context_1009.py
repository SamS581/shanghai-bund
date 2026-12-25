"""Fast actual static city-only BVH ray audit for source camera views.
Build one BVH from visible architectural mesh objects, not repeated scene
depsgraph ray casts. Other occluders omitted, so only candidate city identity,
not complete beauty-render coverage. No scene geometry edits."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from collections import Counter
p=Path.cwd()/'quality-pilot-387';d=p/'south-finance-981';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);bpy.app.driver_namespace['apply_selected_923']('dusk')
verts=[];faces=[];names=[];ids=[];objRows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not o.name.startswith(('solid ','landmark ','873 ','887 ','921 ','868 ','894 ','474 ')):continue
 V=np.asarray([o.matrix_world@x.co for x in o.data.vertices],dtype='f4');P=np.c_[V[:,0],V[:,2],-V[:,1]]
 if P[:,2].max()<275 or P[:,2].min()>2200 or P[:,0].max()<-350 or P[:,0].min()>2300 or P[:,1].max()<7:continue
 start=len(verts);verts.extend([Vector(v) for v in V]);i=len(names);names.append(o.name);objRows.append({'name':o.name,'worldBoundsMin':P.min(0).tolist(),'worldBoundsMax':P.max(0).tolist(),'V':P.tolist(),'F':[list(f.vertices) for f in o.data.polygons]})
 for f in o.data.polygons:faces.append(tuple(start+x for x in f.vertices));ids.append(i)
tree=BVHTree.FromPolygons(verts,faces,all_triangles=False);print('1009 BVH',len(names),len(faces),flush=True)
V={q['name']:q for q in json.load(open(d/'views-981-private.json'))}
B=lambda x:Vector((float(x[0]),float(-x[2]),float(x[1])));Q=lambda v:[float(v[0]),float(v[2]),float(-v[1])];rows=[];selected=set()
for k in ['holdout-143','holdout-229']:
 q=V[k];C=np.array(q['C']);R=np.array(q['R']);F=q['F'];H,W=q['shape'];hitRows=[]
 for py in range(240,555,5):
  for px in range(180,475,5):
   v=np.array([(px+.5-W/2)/F,(py+.5-H/2)/F,1.])@R;direction=B(v);direction.normalize();loc,n,j,dist=tree.ray_cast(B(C),direction,3000.)
   if j is not None:
    name=names[ids[j]];hitRows.append({'pixel':[px,py],'object':name,'pointM':Q(loc)});selected.add(name)
 counts=Counter(q['object'] for q in hitRows);rows.append({'case':k,'counts':counts,'hitRows':hitRows});print(k,counts.most_common(12),flush=True)
geo=[q for q in objRows if q['name'] in selected]
(d/'context-ray-1009-private.json').write_text(json.dumps({'cases':rows,'geometry':geo},indent=2));(d/'context-ray-1009-public.json').write_text(json.dumps({'cases':[{'case':q['case'],'counts':q['counts']} for q in rows],'geometryBounds':[{k:v for k,v in g.items() if k not in ['V','F']} for g in geo],'limits':'Static actual city-only BVH rays from two heldout source poses. Near vegetation, people, and some authored structures omitted, not complete RGB render or ground truth.'},indent=2))
