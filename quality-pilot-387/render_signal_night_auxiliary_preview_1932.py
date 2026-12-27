"""Generate actual physical night preview with linear HDR + Cycles denoising guides.
No scene edits or different camera; source validated default scene remains unchanged.
"""
import bpy,numpy as np,time,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-city-lighting-1927';R=json.load(open(O/'night-city-lighting-public.json'));q=next(v for v in R['views']if v['candidate']=='baseline'and v['label']=='north')
def w(p):return Vector((p[0],-p[2],p[1]))
s=bpy.context.scene;c=s.camera;C=np.array(q['eyeXYZ']);d=np.array(q['direction']);c.location=w(C);c.rotation_euler=(w(C+30*d)-c.location).to_track_quat('-Z','Y').to_euler()
c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*620/1050;c.data.shift_x=c.data.shift_y=0
s.render.resolution_x=960;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;s.cycles.samples=32;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.09
s.view_layers[0].cycles.denoising_store_passes=True;s.render.image_settings.file_format='OPEN_EXR_MULTILAYER';s.render.image_settings.color_depth='32';s.render.filepath=str(O/'night-north-auxiliary.exr');t=time.time()
bpy.ops.render.render(write_still=True)
print('HDR + guides rendered seconds',time.time()-t,flush=True)
