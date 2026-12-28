"""Actual integrated walking-eye view, including different headings and a
source-matched reserved dusk camera. No source pixels rendered as backdrop."""
import bpy,numpy as np,sys,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode,tag,variant=sys.argv[-3:];s=bpy.context.scene;cam=s.camera;C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];W=lambda q: Vector((q[0],-q[2],q[1]));s.frame_set(85)
if tag=='source88':
 q=next(v for v in json.load(open(R/'northern-missing-skyline-camera-private.json')) if v['row']==88)
 cam.location=W(C[88]);cam.rotation_euler=W(np.array(q['cameraFrame'])[2]).to_track_quat('-Z','Y').to_euler();cam.data.lens=q['focalPx']/1500*36;s.render.resolution_x=900;s.render.resolution_y=360
else:
 i=52 if tag=='westnorth'else 66;deps=bpy.context.evaluated_depsgraph_get();loc=W(C[i])+Vector((0,0,2.));g=None
 for _ in range(35):
  hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
  if not hit:break
  if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):g=l;break
  loc=l+Vector((0,0,-.025))
 assert g is not None
 cam.location=g+Vector((0,0,1.65))
 fit=json.load(open(R/'northern-context-wide-roof-fit-private.json'));target=Vector(np.asarray(fit['front']).mean(0));direction=target-cam.location;direction.z=-.055*direction.length
 if tag=='westnorth':
  # Same northern source azimuth, physical eye height rather than photo height.
  q=next(v for v in json.load(open(R/'northern-missing-skyline-camera-private.json')) if v['row']==52);direction=W(np.array(q['cameraFrame'])[2]);direction.z=-.035
 cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();cam.data.lens=25;s.render.resolution_x=800;s.render.resolution_y=600
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
assert mode=='night'
if variant=='soft': print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_night_fixture_pool_softening_2004.py'))['build']()),flush=True)
s.cycles.samples=64;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=True;s.cycles.denoiser='OPENIMAGEDENOISE';s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
s.render.filepath=str(R/f'night-fixture-pool-{tag}-{variant}-actual-private.png');bpy.ops.render.render(write_still=True)

