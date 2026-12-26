"""Actual 900px geometric/appearance benchmark on identical physical cameras.
CP835 base versus combined 1705 scenery, no change to navigation. 
"""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-stair-river-scene-1705';mode=sys.argv[sys.argv.index('--')+1];s=bpy.context.scene;cam=s.camera
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);fw=np.array(cfg['targetXYZ'])-c0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):ob.hide_render=True
s.render.resolution_x=900;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0.;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=True
rows=[]
cases=[('source65',C[65],900),('source68',C[68],900),('source70',C[70],900),('walk',c0,600)]
if mode=='candidate':cases.append(('walk-translated',c0+[-.45,0,-4.],600))
for label,c,h in cases:
 s.render.resolution_y=h;cam.location=w(c);cam.rotation_euler=(w(c+fw)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-'+mode+'-quality.png'));st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':label,'mode':mode,'resolution':[900,h],'samples':20,'seconds':time.time()-st});(O/(mode+'-quality-render-public.json')).write_text(json.dumps(rows,indent=2))
