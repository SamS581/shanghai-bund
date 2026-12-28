"""Actual walking-height westward physical view. No image background."""
import bpy,numpy as np,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';i=int(sys.argv[-2]);tag=sys.argv[-1];C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];s=bpy.context.scene;c=s.camera;deps=bpy.context.evaluated_depsgraph_get();W=lambda q:Vector((q[0],-q[2],q[1]));loc=W(C[i])+Vector((0,0,2.));g=None
for _ in range(35):
 hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
 if not hit:break
 if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):g=l;break
 loc=l+Vector((0,0,-.025))
assert g is not None
c.location=g+Vector((0,0,1.65));o=bpy.data.objects['1651 Asia and Club licensed reference geometry'];V=np.asarray([tuple(o.matrix_world@x.co)for x in o.data.vertices]);target=Vector((np.quantile(V[:,0],.90),np.median(V[:,1]),np.quantile(V[:,2],.70)));a=target-c.location;a.z=.055*a.length;c.rotation_euler=a.to_track_quat('-Z','Y').to_euler()
c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=25;c.data.shift_x=c.data.shift_y=0
s.cycles.samples=96;s.cycles.adaptive_threshold=.055;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.cycles.use_persistent_data=False;s.render.resolution_x=1000;s.render.resolution_y=750;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
layer=s.view_layers[0];layer.use_pass_normal=True;layer.use_pass_z=True;layer.use_pass_diffuse_color=True
s.use_nodes=True;nt=s.node_tree
rn=nt.nodes.new('CompositorNodeRLayers');rn.layer=layer.name
folder=R/f'northern-night-guide-{tag}-private';folder.mkdir(exist_ok=True)
for target,options in [('radiance',('Image',)),('depth',('Depth','Z')),('normal',('Normal',)),('albedo',('Diffuse Color','DiffCol'))]:
 sock=next((rn.outputs.get(k)for k in options if rn.outputs.get(k) is not None),None);assert sock is not None
 o=nt.nodes.new('CompositorNodeOutputFile');o.base_path=str(folder);o.format.file_format='OPEN_EXR';o.format.color_mode='RGB';o.format.color_depth='32';o.file_slots[0].path=target+'-';nt.links.new(sock,o.inputs[0])
s.render.filepath=str(R/f'night-west-walk{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)
