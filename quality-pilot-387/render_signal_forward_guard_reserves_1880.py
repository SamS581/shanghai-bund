"""Render remaining same-camera reserves from duplicate-guard-cleaned candidate."""
import bpy,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-guard-cleanup-1879';s=bpy.context.scene;c=s.camera;cams={q['row']:q for q in json.load(open(J/'signal-forward-source-1868/forward-cameras-public.json'))['views']}
def w(p):return Vector((p[0],-p[2],p[1]))
s.cycles.samples=18;s.cycles.adaptive_threshold=.15;s.cycles.use_denoising=False;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True
rep=[]
for i in [74,78]:
 q=cams[i];W,H=q['W'],q['H'];c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*q['F']/W;c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=W;s.render.resolution_y=H;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=0;s.render.border_max_y=(H-400)/H;s.render.filepath=str(O/f'{i}-cleanup.png');t=time.time();bpy.ops.render.render(write_still=True);rep.append({'row':i,'seconds':time.time()-t})
(O/'remaining-reserves-public.json').write_text(json.dumps(rep,indent=2))
