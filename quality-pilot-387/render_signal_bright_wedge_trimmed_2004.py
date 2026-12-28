"""Actual close human-scale camera in the selected promenade scene."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';frame=int(sys.argv[-1]);d=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_scan_idle_motion_2004.py'))['build']();s=bpy.context.scene;s.frame_set(frame);o=bpy.data.objects['2004 subtle scan idle visitor 00'];V=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);lo,hi=V.min(0),V.max(0);c=(lo+hi)/2
C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];source=Vector((C[52,0],-C[52,2],C[52,1]));target=Vector((c[0],c[1],lo[2]+.76*(hi[2]-lo[2])));direction=source-target;direction.z=0;direction.normalize();cam=s.camera;cam.location=target+direction*2.7;cam.location.z=lo[2]+1.65;cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=48;cam.data.shift_x=cam.data.shift_y=0
s.render.resolution_x=600;s.render.resolution_y=480;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=.30;s.render.border_max_x=.44;s.render.border_min_y=(480-195)/480;s.render.border_max_y=(480-145)/480;s.cycles.samples=16;s.cycles.use_denoising=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
r=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mapped_bank_trimmed_gap_2004.py'))['build']();print(json.dumps(r),flush=True)
layer=s.view_layers[0];layer.use_pass_object_index=True
for obj in bpy.data.objects:
 if obj.type!='MESH':continue
 n=obj.name.lower();obj.pass_index=8 if 'mapped scenic gap promenade closure' in n else 9 if 'mapped scenic gap bank closure' in n else 2 if 'hsr0023-body-054' in n else 3 if 'upper path scoped' in n else 4 if 'continuous graded mapped terrain' in n else 5 if 'water datum' in n else 6 if 'mapped city proxy' in n else 7
s.use_nodes=True;nt=s.node_tree;rn=nt.nodes.new('CompositorNodeRLayers');rn.layer=layer.name
out=nt.nodes.new('CompositorNodeOutputFile');out.base_path=str(R/'bright-wedge-trimmed-id-private');out.format.file_format='OPEN_EXR';out.format.color_depth='32';out.file_slots[0].path='ids-';nt.links.new(rn.outputs['IndexOB'],out.inputs[0])
s.render.filepath=str(R/'bright-wedge-trimmed-crop-private.png');bpy.ops.render.render(write_still=True)
