"""Render corrected physical construction building from translated walking eye positions."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-adjacent-construction-refined-1857';s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck']
def w(v):return Vector((v[0],-v[2],v[1]))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=40;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
rep=[]
for i,xz in enumerate([[242.58,581.85],[249.,588.5]]):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok,xz
 q=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);t=np.array([166,q[1]+4,585]);c.location=w(q);c.rotation_euler=(w(t)-c.location).to_track_quat('-Z','Y').to_euler()
 s.render.filepath=str(O/f'walking-eye-{i}.png');now=time.time();bpy.ops.render.render(write_still=True);rep.append({'positionXYZ':q.tolist(),'eyeHeightM':1.65,'seconds':time.time()-now})
(O/'walking-eyes-public.json').write_text(json.dumps(rep,indent=2))
