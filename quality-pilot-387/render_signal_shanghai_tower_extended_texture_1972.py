"""Depth-gated lower texture-only alternative. Reuse selected exact tower
geometry and angular driver; all camera crops already declared; no fitting
to final reserve images. Prior CP957 runtime renders are exact comparators."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];s=bpy.context.scene;cam=s.camera
D=np.load(O/'east-shanghai-tower-refined-geometry-private.npz');E=np.load(O/'east-shanghai-tower-extended-geometry-private.npz');assert np.array_equal(D['points'],E['points']) and np.array_equal(D['uv'],E['uv'])
ob=bpy.data.objects['1971 refined Shanghai Tower physical shell'];nodes=ob.data.materials[0].node_tree.nodes
for i in range(4):
 node=nodes[f'1971 fixed native tower atlas {i}'];node.image=bpy.data.images.load(str(O/f'east-shanghai-tower-extended-radiance{i}-private.png'))
def w(p):return Vector((p[0],-p[2],p[1]))
plan=json.load(open(O/'east-shanghai-tower-refined-render-public.json'))
s.render.resolution_x=2400;s.render.resolution_y=1400;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(1400*.78-700)/2400;cam.data.lens=36*1350/2400;s.render.use_border=s.render.use_crop_to_border=True
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Texture-only additional stereo-gated lower color; exact selected geometry arrays and UV verified, existing driver unchanged. No production save.','views':[]}
for row in [52,64,70,82]:
 q=next(q for q in plan['views']if q['row']==row and q['variant']=='refined');x,y,X,Y=q['crop'];cam.location=w(C[row]);cam.rotation_euler=w(A[2]).to_track_quat('-Z','Y').to_euler();s.render.border_min_x=x/2400;s.render.border_max_x=X/2400;s.render.border_min_y=1-Y/1400;s.render.border_max_y=1-y/1400
 bpy.context.view_layer.update();s.render.filepath=str(O/f'east-tower{row}-extended-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':row,'seconds':time.time()-t,'crop':q['crop']});(O/'east-shanghai-tower-extended-render-public.json').write_text(json.dumps(rep,indent=2))
