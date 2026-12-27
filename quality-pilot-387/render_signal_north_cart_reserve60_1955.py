"""Actual source-defined crop compare, fixed source row60 reserve. Load cart scene,
toggle only cart collection. No photo-derived geometry changes."""
import bpy,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vendor-fixtures-1954';Q=json.load(open(O/'cart-reserve60-public.json'));s=bpy.context.scene;c=s.camera;coll=bpy.data.collections['1955 source-bounded blue service cart']
def w(p):return Vector((p[0],-p[2],p[1]))
c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];s.render.resolution_percentage=100;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=36*Q['F']/Q['W'];s.render.use_border=s.render.use_crop_to_border=True;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False
# Source-defined board containing rear/side cart and surrounding walkway.
box=(198,323,267,365);x0,y0,x1,y1=box;s.render.border_min_x=x0/840;s.render.border_max_x=x1/840;s.render.border_min_y=1-y1/600;s.render.border_max_y=1-y0/600
rep={'sourceCrop':box,'limits':'Actual same-camera crop render with only cart visibility toggled; source60 not used in fit/bake. Dynamic people remain in reference.','views':[]}
for label,hide in [('baseline',True),('candidate',False)]:
 coll.hide_render=hide;bpy.context.view_layer.update();s.render.filepath=str(O/f'source60-cart-{label}.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':label,'seconds':time.time()-t});(O/'source60-cart-render-public.json').write_text(json.dumps(rep,indent=2))
