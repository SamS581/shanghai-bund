"""One Blender process per comparison view to bound BVH memory.
Use identical camera crop or actual 1.65 m walking height.
"""
import bpy,numpy as np,json,sys,time
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';i=int(sys.argv[-3]);kind=sys.argv[-2];label=sys.argv[-1];s=bpy.context.scene;cam=s.camera;row=json.load(open(R/'hotel-wall-reserve-camera-private.json'))[str(i)]
def W(v):return Vector((v[0],-v[2],v[1]))
C=np.array(row['centerMap']);A=np.array(row['frame']);K=np.array(row['K']);cam.location=W(C);v=np.array([W(x)for x in A]);cam.rotation_euler=Matrix(np.column_stack([v[0],-v[1],-v[2]])).to_euler();cam.data.lens=36*K[0,0]/1800;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512' if label.endswith('-512') else '1024';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50
if label.startswith('observed'):
 for m in bpy.data.materials:
  if m.use_nodes and m.name.startswith('1988 dusk lower') and m.node_tree.nodes.get('Historical fallback toggle'):
   m.node_tree.nodes['Historical fallback toggle'].outputs[0].default_value=0.0
   mix=next(n for n in m.node_tree.nodes if n.type=='MIX_RGB')
   for link in list(mix.inputs[0].links):m.node_tree.links.remove(link)
   mix.inputs[0].default_value=1.0
if label=='diffuse':
 for m in bpy.data.materials:
  if m.use_nodes and m.name.startswith('1987 CC BY-SA') and m.node_tree.nodes.get('Photo-physical balance'):m.node_tree.nodes['Photo-physical balance'].inputs[0].default_value=.15
if kind=='reserve':
 crop=json.load(open(R/'hotel-connected-warp-render-public.json'));x,y,X,Y=next(j['crop']for j in crop['views']if j['wholePhotoReserve']==i);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
else:
 s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31
 start=W(C);dr=Vector((0,0,-1));ground=None;deps=bpy.context.evaluated_depsgraph_get()
 for k in range(25):
  hit,l,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not hit:break
  if n.z>.7 and l.z<C[1]-.25 and 'guard'not in o.name.lower():ground=float(l.z);break
  start=l+dr*.01
 assert ground is not None
 cam.location=W(C);cam.location.z=ground+1.65;d=W(A[2]);d.z=.085;cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
bpy.context.view_layer.update();s.render.filepath=str(R/f'hotel-dusk-native-{kind}{i}-{label}-private.png');t0=time.time();bpy.ops.render.render(write_still=True);print('RENDERED',kind,i,label,time.time()-t0,flush=True)
