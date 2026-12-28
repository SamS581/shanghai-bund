"""Actual integrated walking-eye view, including different headings and a
source-matched reserved dusk camera. No source pixels rendered as backdrop."""
import bpy,numpy as np,sys,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode,tag=sys.argv[-2:];s=bpy.context.scene;cam=s.camera;C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];W=lambda q: Vector((q[0],-q[2],q[1]));s.frame_set(85)
if tag in ('candidate','candidate-glare'): print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_night_rail_lantern_balance_2004.py'))['build']()),flush=True)
if tag=='source88':
 q=next(v for v in json.load(open(R/'northern-west-extended-camera-private.json')) if v['row']==88)
 cam.location=W(C[88]);cam.rotation_euler=W(np.array(q['cameraFrame'])[2]).to_track_quat('-Z','Y').to_euler();cam.data.lens=q['focalPx']/1500*36;s.render.resolution_x=900;s.render.resolution_y=360
else:
 i=52;deps=bpy.context.evaluated_depsgraph_get();loc=W(C[i])+Vector((0,0,2.));g=None
 for _ in range(35):
  hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
  if not hit:break
  if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):g=l;break
  loc=l+Vector((0,0,-.025))
 assert g is not None
 cam.location=g+Vector((0,0,1.65))
 fit=json.load(open(R/'northern-context-wide-roof-fit-private.json'));target=Vector(np.asarray(fit['front']).mean(0));direction=target-cam.location;direction.z=-.055*direction.length
 if True:
  # Same northern source azimuth, physical eye height rather than photo height.
  q=next(v for v in json.load(open(R/'northern-west-extended-camera-private.json')) if v['row']==52);direction=W(np.array(q['cameraFrame'])[2]);direction.z=-.035
 cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();cam.data.lens=25;s.render.resolution_x=600;s.render.resolution_y=450
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.cycles.samples=64;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
# This Blender build lacks OIDN. Capture physical passes for the existing
# independently tested geometry-guided denoising procedure.
layer=s.view_layers[0];layer.use_pass_normal=True;layer.use_pass_z=True;layer.use_pass_diffuse_color=True
s.use_nodes=True;nt=s.node_tree
rn=nt.nodes.new('CompositorNodeRLayers');rn.layer=layer.name
folder=R/f'northern-night-guide-railbalance52-{tag}-private';folder.mkdir(exist_ok=True)
for target,options in [('radiance',('Image',)),('depth',('Depth','Z')),('normal',('Normal',)),('albedo',('Diffuse Color','DiffCol'))]:
 sock=next((rn.outputs.get(k)for k in options if rn.outputs.get(k) is not None),None);assert sock is not None,(target,list(rn.outputs.keys()));o=nt.nodes.new('CompositorNodeOutputFile');o.base_path=str(folder);o.format.file_format='OPEN_EXR';o.format.color_mode='RGB';o.format.color_depth='32';o.file_slots[0].path=target+'-';nt.links.new(sock,o.inputs[0])
s.render.filepath=str(R/f'night-rail-lantern-balance-walk52-{mode}-{tag}-actual-private.png');bpy.ops.render.render(write_still=True)

