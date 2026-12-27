import bpy,json,sys,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-tree-instance-fresh-reserves-1833';s=bpy.context.scene;c=s.camera;lab=sys.argv[-1];assert lab in ['baseline','candidate']
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def w(v):return Vector((v[0],-v[2],v[1]))
r=[]
for q in json.load(open(O/'fresh-camera-public.json'))['views']:
 c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();width,height=q['W'],q['H'];c.data.lens=36*q['F']/width;s.render.resolution_x=width;s.render.resolution_y=height;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=q['crop'];s.render.border_min_x=x0/width;s.render.border_max_x=x1/width;s.render.border_min_y=(height-y1)/height;s.render.border_max_y=(height-y0)/height
 s.render.filepath=str(O/f"{q['row']}-{lab}.png");t=time.time();bpy.ops.render.render(write_still=True);r.append({'view':q['row'],'label':lab,'seconds':time.time()-t})
(O/f'{lab}-actual-public.json').write_text(json.dumps(r,indent=2))
