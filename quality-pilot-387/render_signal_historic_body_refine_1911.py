"""Actual paired source-calibrated and translated eye renders for the south-forward Huarong candidate."""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-forward-source-1868';O=J/'signal-south-historic-body-refined-1911';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
s=bpy.context.scene;c=s.camera;bpy.context.view_layer.update();mode=sys.argv[-1];assert mode in ('baseline','candidate')
def w(p):return Vector((p[0],-p[2],p[1]))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
crop=[600,0,1100,420];res=[74,76,80]
def render(name):
 s.render.filepath=str(O/(name+'.png'));now=time.time();bpy.ops.render.render(write_still=True);print(name,time.time()-now,flush=True)
def look(i):
 q=cams[i];assert q['role']=='local reserve';c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
if mode=='candidate':
 import shutil
 prior=J/'signal-historic-occlusion-render-1905'
 for i in res:shutil.copy2(prior/f'{i}-upper-candidate.png',O/f'{i}-baseline.png')
 shutil.copy2(prior/'eye-candidate.png',O/'eye-baseline.png')
 exec(compile((Path.cwd()/'quality-pilot-387/fix_signal_historic_body_visibility_1911.py').read_text(),'fix_signal_historic_body_visibility_1911.py','exec'))
 c=s.camera;cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
for i in res:look(i);render(f'{i}-{mode}')
# Same camera along actual route with source-supported pavement, natural eye height.
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@k).z);C=np.array([xz[0],gy+1.65,xz[1]]);target=C+np.array([.18*25,3.,.98*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*690/1050;s.cycles.samples=32;render(f'eye-{mode}')
if mode=='candidate':
 bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-historic-body-refined-1911.blend'))
