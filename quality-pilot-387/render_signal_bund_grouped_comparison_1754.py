"""Render existing selected body from frozen global reserve cameras, then grouped-aperture candidate under identical settings."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-bund-large-aperture-render-1736';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;c.data.shift_x=c.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))};rep={'limits':'Frozen prior-scene crops for grouped aperture validation.','actualViews':[]}
for lab,i,crop in [('reserve2','2248926842645933',[160,265,290,435]),('reserve3','1778329123243485',[70,235,195,385])]:
 q=rows[i];assert q['role']=='appearance-reserve';c.location=w(q['candidateCameraLocalM']);c.rotation_euler=(w([153,16,500])-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*410/800;s.render.resolution_x=800;s.render.resolution_y=650;x0,y0,x1,y1=crop;s.render.border_min_x=x0/800;s.render.border_max_x=x1/800;s.render.border_min_y=(650-y1)/650;s.render.border_max_y=(650-y0)/650;s.render.filepath=str(O/(lab+'-baseline.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab+'-baseline','seconds':time.time()-t})
(O/'prior-body-render-public.json').write_text(json.dumps(rep,indent=2))
exec(compile(Path('quality-pilot-387/render_signal_bund_large_aperture_1736.py').read_text(),'render_signal_bund_large_aperture_1736.py','exec'),globals())
