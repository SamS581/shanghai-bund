"""Source-evidenced physical asphalt/lower paving. Target material scope only,
not a global exposure lift. Compare actual independent reserve and upper walk."""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-lower-asphalt-material-candidate-1721';O=J/'signal-lower-material-render-1724';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
names=['1651 lower stone and city land, inferred grade','1651 mapped carriageway micro-asphalt'];old=[bpy.data.materials[x]for x in names];new=[];rep={'limits':'Source 67/68/69 gated training photo sRGB medians asphalt[74,63,54], stone[163,158,155], photographed luminance ratio .1525; no calibrated albedo/exposure. Proposed nominal physical colors asphalt[.10,.095,.085], stone[.40,.39,.38], approximate roughness/microrelief. Only exact two material slots changed; no geometry or route change.','materialAudit':[],'actualViews':[]}
for i,m in enumerate(old):
 c=(.40,.39,.38)if i==0 else(.10,.095,.085);q=m.copy();q.name='1724 source-informed '+m.name;q.use_nodes=True;n=q.node_tree.nodes;l=q.node_tree.links;out=next(a for a in n if a.type=='OUTPUT_MATERIAL'and a.is_active_output);prior=[{'name':p.name,'baseColor':list(p.inputs['Base Color'].default_value),'linked':p.inputs['Base Color'].is_linked,'roughness':p.inputs['Roughness'].default_value}for p in n if p.type=='BSDF_PRINCIPLED'];b=n.new('ShaderNodeBsdfPrincipled');b.inputs['Roughness'].default_value=.78 if i==0 else .86;geo=n.new('ShaderNodeNewGeometry');micro=n.new('ShaderNodeTexNoise');micro.inputs['Scale'].default_value=75 if i==0 else 110;micro.inputs['Detail'].default_value=2.5;l.new(geo.outputs['Position'],micro.inputs['Vector']);broad=n.new('ShaderNodeTexNoise');broad.inputs['Scale'].default_value=1.4;broad.inputs['Detail'].default_value=2.;l.new(geo.outputs['Position'],broad.inputs['Vector']);mix=n.new('ShaderNodeMixRGB');mix.inputs[0].default_value=.28;l.new(micro.outputs['Fac'],mix.inputs[1]);l.new(broad.outputs['Fac'],mix.inputs[2]);r=n.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(*(np.array(c)*.68),1);r.color_ramp.elements[1].color=(*(np.array(c)*1.14),1);l.new(mix.outputs[0],r.inputs[0]);l.new(r.outputs['Color'],b.inputs['Base Color']);bn=n.new('ShaderNodeBump');bn.inputs['Distance'].default_value=.0008 if i==0 else .0018;bn.inputs['Strength'].default_value=.55;l.new(micro.outputs['Fac'],bn.inputs['Height']);l.new(bn.outputs['Normal'],b.inputs['Normal']);l.new(b.outputs[0],out.inputs['Surface']);q.cycles.emission_sampling='NONE';new.append(q);rep['materialAudit'].append({'old':m.name,'priorPrincipled':prior,'new':q.name,'nominalRGB':c})
slots=[]
for o in s.objects:
 if o.type!='MESH':continue
 for i,m in enumerate(o.data.materials):
  if m in old:slots.append((o,i,old.index(m)))
rep['scope']=[{'object':o.name,'slot':i,'material':old[k].name}for o,i,k in slots]
def state(enabled):
 for o,i,k in slots:o.data.materials[i]=new[k]if enabled else old[k]
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def look(C,T,W,H,lens):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;s.render.resolution_x=W;s.render.resolution_y=H
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'lower-material-render-public.json').write_text(json.dumps(rep,indent=2))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))};r2=rows['2248926842645933'];assert r2['role']=='appearance-reserve';q=next(z for z in json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-public.json'))['cameraDiagnostics']if z['name']=='mapped-footway');cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))
tests=[('reserve2',r2['candidateCameraLocalM'],[153.,16.,500.],800,650,36*410/800),('lower-diagnostic',q['xyz'],[170.,-1.8,497.],800,533,30),('upper-walk',cfg['actualWalkingHeightCameraXYZ'],[153.,7.,500.],900,600,35)]
for label,C,T,W,H,lens in tests:
 look(C,T,W,H,lens)
 for tag,enabled in [('baseline',False),('candidate',True)]:
  state(enabled);render(label+'-'+tag)
state(True);bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-material-candidate-1724.blend'))
