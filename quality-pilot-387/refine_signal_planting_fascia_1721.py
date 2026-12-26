"""Appearance-only alternative for inferred supporting fascia: subtle
stone joints and roughness; no new geometry or measured claim."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-planting-terrace-render-1718';O=J/'signal-planting-fascia-refine-1721';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
m=next(x for x in bpy.data.materials if x.name.startswith('1718 inferred warm-neutral bounded retaining support'));n=m.node_tree.nodes;l=m.node_tree.links;b=next(x for x in n if x.type=='BSDF_PRINCIPLED');g=json.load(open(J/'signal-north-planting-border-candidate/north-planting-border-public.json'));D=g['directionXZ'];origin=g['originXZ'];Y=g['grassY'];geo=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=(origin[0],-origin[1],Y)
dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=(D[0],-D[1],0)
sp=n.new('ShaderNodeSeparateXYZ');l.new(sub.outputs[0],sp.inputs[0]);uv=n.new('ShaderNodeCombineXYZ');l.new(dot.outputs['Value'],uv.inputs['X']);l.new(sp.outputs['Z'],uv.inputs['Y'])
bt=n.new('ShaderNodeTexBrick');bt.inputs['Scale'].default_value=1;bt.inputs['Brick Width'].default_value=1.10;bt.inputs['Row Height'].default_value=.31;bt.inputs['Mortar Size'].default_value=.003;bt.inputs['Mortar Smooth'].default_value=.002;bt.inputs['Color1'].default_value=(.226,.233,.225,1);bt.inputs['Color2'].default_value=(.213,.225,.213,1);bt.inputs['Mortar'].default_value=(.159,.166,.159,1);l.new(uv.outputs[0],bt.inputs['Vector'])
old=b.inputs['Base Color'].links[0].from_socket if b.inputs['Base Color'].is_linked else None;mix=n.new('ShaderNodeMixRGB');mix.blend_type='MIX';mix.inputs[0].default_value=.77
if old:l.new(old,mix.inputs[1])
else:mix.inputs[1].default_value=b.inputs['Base Color'].default_value
l.new(bt.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],b.inputs['Base Color'])
norm=b.inputs['Normal'].links[0].from_socket if b.inputs['Normal'].is_linked else None;bn=n.new('ShaderNodeBump');bn.invert=True;bn.inputs['Distance'].default_value=.003;bn.inputs['Strength'].default_value=.60;l.new(bt.outputs['Fac'],bn.inputs['Height'])
if norm:l.new(norm,bn.inputs['Normal'])
l.new(bn.outputs['Normal'],b.inputs['Normal'])
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.11;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def look(C,T,W,H,lens):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;s.render.resolution_x=W;s.render.resolution_y=H
rep={'limits':'Modeled joint widths and dimensions are inferred typical stone masonry details, not directly measured facade. Only material changes, exact candidate geometry same. Source nearby stone color estimates retained.','actualViews':[]}
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'fascia-render-public.json').write_text(json.dumps(rep,indent=2))
rows=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'];look(rows[0]['xyz'],[176.1,-1.,495.],900,600,25);render('eyeA-refined');q=next(z for z in json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-public.json'))['cameraDiagnostics']if z['name']=='mapped-footway');look(q['xyz'],[170.,-1.8,497.],800,533,30);render('lower-diagnostic-refined')
bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-planting-fascia-refined-1721.blend'))
