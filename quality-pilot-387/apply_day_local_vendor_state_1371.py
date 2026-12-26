"""Mode-specific temporary activity, based on three real TRAIN day views.
Hide only original 2026 central cart/umbrella group near x30,z122 in day
candidate, preserve all permanent fixtures/rail and cloned vendor groups.
Restore baseline visibility in other modes. No permanent removal."""
import bpy,json,numpy as np,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/day-activity-1370';e=json.load(open(p/'evidence-1370-public.json'));assert len(e['trainingRows'])==3
prefix=('observed umbrella','photo-guided red cart','red cart upright','umbrella hanging valance','umbrella support rib','observed red vendor display light','observed cart ','observed blue vendor display light')
rows=[]
for ob in bpy.data.objects:
 if not ob.name.startswith(prefix):continue
 if ob.type=='MESH':a=np.array([list(ob.matrix_world@Vector(v)) for v in ob.bound_box]);c=a.mean(0)
 else:c=np.asarray(ob.matrix_world.translation)
 if not (27.<c[0]<35. and 117.<-c[1]<130.):continue
 rows.append((ob,bool(ob.hide_render),c.tolist()))
assert len(rows)>=10,('No expected original cart fixture group',len(rows))
prior=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 for ob,h,c in rows:ob.hide_render=h
 prior(m)
 if m=='day' and os.getenv('BUND_DAY_LOCAL_VENDOR_OFF','0')=='1':
  for ob,h,c in rows:ob.hide_render=True
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1371-public.json').write_text(json.dumps({'selectedOriginalTemporaryObjects':len(rows),'names':[ob.name for ob,_,_ in rows],'limits':'Actual 2025 day source-conditioned temporary visibility. Existing dusk/night activity and other cart groups unchanged. No permanent deletion or collision change.'},indent=2));print('1371 original temporary vendor local DAY masks',len(rows),flush=True)
