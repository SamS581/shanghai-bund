"""Actual higher-sample illumination check of measured supported lamp/pier
candidate. Light output is visual approximation, not real lamp wattage."""
import bpy,json,time,math,numpy as np
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-lantern-render-1712';O=J/'signal-lantern-quality-1716';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
for ob in s.objects:
 if ob.type=='LIGHT' and ob.name.startswith('1712 inferred'):ob.data.energy=230.;ob.hide_render=False
for m in bpy.data.materials:
 if m.name.startswith('1712 opal tapered shade'):
  b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Emission Strength'].default_value=2.25
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=56;s.cycles.adaptive_threshold=.05;s.render.use_persistent_data=False
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=900;s.render.resolution_y=600
rep={'limits':'230 Blender watt value is estimated for visual output; not measured fixture power. Higher samples reduce Monte Carlo noise; RGB-only OIDN optional downstream preview separate from raw. Same exact observed lamp/pier envelope and original surroundings.','actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def render(label,C,T):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'resolution':[900,600],'samples':56,'seconds':time.time()-t});(O/'lantern-quality-public.json').write_text(json.dumps(rep,indent=2))
rows=json.load(open(A/'lantern-render-public.json'))['cameras']
for q in rows:render(q['label']+'-230W-quality',q['xyz'],q['target'])
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-unified-night-lantern-230W-quality-1716.blend'))
