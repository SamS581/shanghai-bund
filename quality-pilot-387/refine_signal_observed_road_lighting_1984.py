"""Photometric artistic calibration test for actual triangulated road-light
positions. Restore prior unrelated city pools; tune only modeled energy
and camera-independent environment fill. No claim to actual photometry."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A=Q['C'],Q['frame'];s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
old=[]
rep0=json.load(open(O/'road-warm-night-render-public.json'))
for rec in rep0['supports']:
 name=rec.get('replacedInferredPool')
 if name:
  ob=s.objects[name];ob.hide_render=False;old.append(name)
ls=[o for o in s.objects if o.type=='LIGHT'and o.name.startswith('1983 ')and 'inferred physical warm pool'in o.name]
assert len(ls)==3
for l in ls:l.data.energy=820.;l.hide_render=False;l.data.spot_blend=.82
# Increase non-camera sky fill modestly; preserve skyline, visible sky
# and existing luminous façades. This is inferred urban bounce/scatter,
# not a measurement of actual local night radiance.
bgs=[n for n in s.world.node_tree.nodes if n.type=='BACKGROUND'];b=max(bgs,key=lambda n:n.inputs['Strength'].default_value);before=float(b.inputs['Strength'].default_value);assert before>2.5;b.inputs['Strength'].default_value=4.1
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;deps=bpy.context.evaluated_depsgraph_get()
views=[]
for i in [65,67]:
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(25):
  h,l,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not h:break
  if n.z>.7 and l.z<C[i,1]-.25 and 'guard'not in o.name.lower():z=float(l.z);break
  start=l+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65;d=w(A[2]);d.z=-.035;cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 s.render.filepath=str(O/f'road-warm-night-eye{i}-refined-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'walkingStation':i,'eyeHeightM':1.65,'seconds':time.time()-t})
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/'road-warm-night-refined-public.json').write_text(json.dumps({'limits':'Inferred modeled night emission power and environment bounce; actual three positions source-triangulated; no actual nighttime photometric ground truth.','restoredPriorGenericPools':old,'actualCenterLightCount':len(ls),'trialEnergyPerLampW':820,'noncameraWorldFillPrior':before,'noncameraWorldFillNew':4.1,'views':views},indent=2));bpy.ops.file.pack_all();bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-observed-warm-lamps-refined-1984-trial.blend'))
