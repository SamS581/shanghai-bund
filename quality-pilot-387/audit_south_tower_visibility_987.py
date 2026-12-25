"""Raycast exact current southern eye pose to isolate old occluding geometry.
Run on unchanged 959 and after 985, never assume a name scan proves absence.
No scene rendering; record object IDs and actual visible points only."""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'south-finance-981';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);bpy.app.driver_namespace['apply_selected_923']('night')
C=np.array(json.load(open(p/'integrated-physical-925-actual/south-longitudinal-night-report.json'))['cameraWorldM']);fw=np.array([70,3,290])-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);f=640/(2*np.tan(np.deg2rad(78/2)));B=lambda x:Vector((float(x[0]),float(-x[2]),float(x[1])));Q=lambda v:[float(v[0]),float(v[2]),float(-v[1])]
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();rows=[]
for py in range(202,337,6):
 for px in range(267,309,5):
  v=np.array([(px+.5-320)/f,(py+.5-320)/f,1.])@R;ray=B(v);ray.normalize();hit,loc,normal,i,o,mat=bpy.context.scene.ray_cast(deps,B(C),ray,distance=3000.)
  if hit:rows.append({'pixel':[px,py],'object':o.name,'pointM':Q(loc),'distanceM':float((loc-B(C)).length),'hideRender':bool(o.hide_render)})
from collections import Counter
counts=Counter(q['object'] for q in rows if not q['hideRender'])
variant=os.environ.get('BUND_VIS_VARIANT','base');(d/f'visibility-987-{variant}-public.json').write_text(json.dumps({'candidate':variant,'rows':rows,'objectCounts':counts,'limits':'Scene mesh ray casts at exact current eye camera, not beauty-render ID; hidden-render and transparent geometry can differ. Diagnose rather than delete objects.'},indent=2));print('987',variant,counts.most_common(15),flush=True)
