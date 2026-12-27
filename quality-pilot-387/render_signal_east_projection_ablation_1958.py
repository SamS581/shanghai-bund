"""Diagnostic actual same-camera east skyline test of two existing photo projection layers.
No geometry modifications. First preserve first projector and bypass second, then
render physical fallback. Results are ablations, not automatically selected."""
import bpy,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-skyline-audit-1957';Q=next(q for q in json.load(open(J/'signal-north-water-1951/water-extra-cameras-public.json'))if q['row']==45);s=bpy.context.scene;c=s.camera
materials=[m for m in bpy.data.materials if m.use_nodes and m.name.startswith('1672 projected 407 east dusk')];assert len(materials)==6
def w(p):return Vector((p[0],-p[2],p[1]))
c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];s.render.resolution_percentage=100;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=36*Q['F']/Q['W'];s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=125/840;s.render.border_max_x=835/840;s.render.border_min_y=1-325/600;s.render.border_max_y=1-68/600
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
rep={'limits':'Diagnostic actual raw same-camera crop, original two projection layers compared to first-only and physical-only. Six materials, scene geometry unchanged. Source45 local photographic diagnostic, not an independent validation of future tuning.','sourceCrop':[125,68,835,325],'materials':[m.name for m in materials],'views':[]}
for label,node in [('current','Mix Shader.001'),('first-projector-only','Mix Shader'),('physical-only','Principled BSDF')]:
 for m in materials:
  n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');b=n.get(node);assert out and b,(m.name,node);l.new(b.outputs[0],out.inputs['Surface'])
 s.render.filepath=str(O/f'east45-ablation-{label}.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':label,'seconds':time.time()-now});(O/'east45-ablation-render-public.json').write_text(json.dumps(rep,indent=2))
