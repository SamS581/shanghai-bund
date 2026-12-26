"""Render a compact physical scene at the exact calibrated source camera
centers and the matching rectilinear heading for subsequent tests.
No photograph is composited into the render, and source65/62 are training."""
import bpy,numpy as np,json,time,sys
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-river-source-reference-1669';O.mkdir(exist_ok=True)
d=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=d['C']
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));delta=np.array(cfg['targetXYZ'])-np.array(cfg['actualWalkingHeightCameraXYZ'])
s=bpy.context.scene;cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.cycles.samples=12;s.cycles.adaptive_threshold=.13;s.cycles.use_denoising=False;s.render.use_persistent_data=False
rows=[];suffix=sys.argv[sys.argv.index('--')+1]if '--'in sys.argv else '1668-baseline'
for i in (65,62):
 c=C[i];cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'source{i}-{suffix}-actual.png');st=time.time();bpy.ops.render.render(write_still=True);rows.append({'cameraIndex':i,'cameraXYZ':c.tolist(),'directionXYZ':delta.tolist(),'seconds':time.time()-st})
 (O/(suffix+'-public.json')).write_text(json.dumps({'views':rows,'limit':'Source cameras used in prior training; comparison is diagnostic and not an independent whole-photo test.'},indent=2))
