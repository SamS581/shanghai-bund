"""Actual physical walking-height view toward source-measured upper promenade
lamp with actual normal, albedo, depth and radiance EXR guides. No photo cutout."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';i=int(sys.argv[-2]);tag=sys.argv[-1];Q=np.load(R/'lower-plaza-curb-wide-camera-private.npz');C=Q['C'];D=json.loads((R/'upper-lantern-front-native-fit-private.json').read_text());s=bpy.context.scene;cam=s.camera;deps=bpy.context.evaluated_depsgraph_get();p=C[i];W=lambda q:Vector((q[0],-q[2],q[1]));loc=W(p)+Vector((0,0,2.));g=None
for _ in range(35):
 hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
 if not hit:break
 if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):g=l;break
 loc=l+Vector((0,0,-.025))
assert g is not None,(i,'no physical walk support');cam.location=g+Vector((0,0,1.65));target=W(D['cap']);d=target-cam.location;d.z=.02*d.length;cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=22;cam.data.shift_x=cam.data.shift_y=0;s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=800;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;s.render.filepath=str(R/f'upper-lantern-front-eye-height-{i}-{tag}-private.png')
layer=s.view_layers[0];layer.use_pass_normal=True;layer.use_pass_z=True;layer.use_pass_diffuse_color=True
s.use_nodes=True;nt=s.node_tree;rn=nt.nodes.new('CompositorNodeRLayers');rn.layer=layer.name
folder=R/f'northern-night-guide-{tag}-private';folder.mkdir(exist_ok=True)
for target,options in [('radiance',('Image',)),('depth',('Depth','Z')),('normal',('Normal',)),('albedo',('Diffuse Color','DiffCol'))]:
 sock=next((rn.outputs.get(k)for k in options if rn.outputs.get(k) is not None),None);assert sock is not None,(target,list(rn.outputs.keys()));o=nt.nodes.new('CompositorNodeOutputFile');o.base_path=str(folder);o.format.file_format='OPEN_EXR';o.format.color_mode='RGB';o.format.color_depth='32';o.file_slots[0].path=target+'-';nt.links.new(sock,o.inputs[0])
bpy.ops.render.render(write_still=True)
