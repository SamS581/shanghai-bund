"""Actual 1.65m eye-height views over the new connected physical deck, not capture tripod height."""
import bpy,json,numpy as np,time
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-connected-eyeheight-1800';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
paths=[bpy.data.objects[n] for n in ['1792 connected graded photographic-pattern stone deck','1656 upper path scoped to fitted landward edge']]
def ground(xz):
 vals=[]
 for ob in paths:
  inv=ob.matrix_world.inverted();h,p,n,ix=ob.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.)
  if h:vals.append(((ob.matrix_world@p).z,ob.name))
 return max(vals)if vals else (None,None)
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=35;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=1050;s.render.resolution_y=660;c.data.lens=36*620/1050
rep={'limits':'Ground rays intersect actual candidate deck, eye height 1.65m. Two different eye-height viewpoints, one towards architecture and one toward the river; visual only, not an expanded validated navigation path.','views':[]}
for lab,xz,heading in [('west-eye',[238.05,576.72],[-.9,.25]),('river-eye',[242.58,581.85],[.92,-.18]),('translated-west-eye',[245.0,584.7],[-.9,.30])]:
 y,name=ground(xz);assert y is not None,(xz,'no surface');pos=np.array([xz[0],y+1.65,xz[1]]);t=pos+np.array([heading[0]*25,.95,heading[1]*25]);c.location=w(pos);c.rotation_euler=(w(t)-c.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(lab+'-private.png'));tm=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':lab,'cameraXYZ':pos.tolist(),'groundY':float(y),'groundObject':name,'eyeHeightM':1.65,'seconds':time.time()-tm});(O/'eyeheight-public.json').write_text(json.dumps(rep,indent=2))
