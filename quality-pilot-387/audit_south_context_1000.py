"""Actual source-camera scene ray IDs around the newly reconstructed crown.
Detect surrounding oversize geometry and compare its source projection
without deleting or changing anything. Not RGB photo ground truth."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
from collections import Counter
p=Path.cwd()/'quality-pilot-387';d=p/'south-finance-981'
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);bpy.app.driver_namespace['apply_selected_923']('dusk')
V={q['name']:q for q in json.load(open(d/'views-981-private.json'))}
B=lambda x:Vector((float(x[0]),float(-x[2]),float(x[1])));Q=lambda v:[float(v[0]),float(v[2]),float(-v[1])]
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();allrows=[];names=set()
for k in ['holdout-143','holdout-229']:
 q=V[k];C=np.array(q['C']);R=np.array(q['R']);F=q['F'];H,W=q['shape'];rows=[]
 for py in range(240,555,5):
  for px in range(180,475,5):
   v=np.array([(px+.5-W/2)/F,(py+.5-H/2)/F,1.])@R;ray=B(v);ray.normalize();hit,loc,normal,i,o,mat=bpy.context.scene.ray_cast(deps,B(C),ray,distance=3000.)
   if hit and not o.hide_render:
    rows.append({'pixel':[px,py],'object':o.name,'pointM':Q(loc)});names.add(o.name)
 counts=Counter(x['object'] for x in rows);allrows.append({'case':k,'rows':rows,'counts':counts});print('1000',k,counts.most_common(15),flush=True)
geo=[]
for name in names:
 o=bpy.data.objects.get(name)
 if o is None or o.type!='MESH' or not any(k in name.lower() for k in ['solid','landmark','spire','context']):continue
 v=np.array([o.matrix_world@x.co for x in o.data.vertices]);P=np.c_[v[:,0],v[:,2],-v[:,1]];geo.append({'name':name,'minM':P.min(0).tolist(),'maxM':P.max(0).tolist(),'V':P.tolist(),'F':[list(f.vertices) for f in o.data.polygons]})
(d/'context-ray-1000-private.json').write_text(json.dumps({'cases':allrows,'geometry':geo},indent=2));(d/'context-ray-1000-public.json').write_text(json.dumps({'counts':[{'case':q['case'],'counts':q['counts']} for q in allrows],'geometryBounds':[{k:v for k,v in g.items() if k not in ['V','F']} for g in geo],'limits':'Actual scene ray geometry, not final RGB; source camera pose holdout but no colors used to change geometry.'},indent=2))
