"""Actual open-licensed overcast stone material style, 5mm/texel, relative
linear albedo and corroborated narrow longitudinal joint bump. Retains
measured dark stripe pattern, existing mode gains and physical roughness.
No scene-location texture or global geometric claim."""
import bpy,json,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=p/'commons-day-568';r=json.load(open(src/'stone-detail-568-report.json'));pat={q['tile']:q for q in json.load(open(p/'paving-patterns.json'))['tiles']}
L,W=r['extentM'];albedo=bpy.data.images.load(str(src/'stone-relative-568.png'),check_existing=True);albedo.colorspace_settings.name='Non-Color';albedo.pack()
height=bpy.data.images.load(str(src/'stone-height-568.png'),check_existing=True);height.colorspace_settings.name='Non-Color';height.pack()
rows=[]
for ma in bpy.data.materials:
 if not ma.name.startswith('physically tiled paving tile-') or not ma.use_nodes:continue
 tile=ma.name.split()[-1];q=pat.get(tile)
 if q is None:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF')
 if not b:continue
 theta=math.atan(q['slopeDzDx']);extU=L;phase=0.
 if tile=='tile-07':
  # Independent route-native repeat fit agrees within ~4%; respect it locally.
  native=json.load(open(p/'native-joints-562-report.json'))['tiles'][0]['fits'][0]
  if native['accepted']:extU=5*native['pitchM'];phase=native['phase']/5
 old=b.inputs['Base Color'].links[0].from_socket if b.inputs['Base Color'].is_linked else None
 if old is None:continue
 # Replace generic micrograin only, preserving lower-frequency selected source.
 previous=n.get('Native grain diffuse multiplier 496')
 if previous:previous.inputs[0].default_value=0.
 geo=n.new('ShaderNodeNewGeometry');u=n.new('ShaderNodeVectorMath');u.operation='DOT_PRODUCT';u.inputs[1].default_value=(math.cos(theta)/extU,-math.sin(theta)/extU,0);l.new(geo.outputs['Position'],u.inputs[0]);v=n.new('ShaderNodeVectorMath');v.operation='DOT_PRODUCT';v.inputs[1].default_value=(-math.sin(theta)/W,-math.cos(theta)/W,0);l.new(geo.outputs['Position'],v.inputs[0])
 ph=n.new('ShaderNodeMath');ph.operation='SUBTRACT';ph.inputs[1].default_value=phase;l.new(u.outputs['Value'],ph.inputs[0]);vec=n.new('ShaderNodeCombineXYZ');l.new(ph.outputs[0],vec.inputs['X']);l.new(v.outputs['Value'],vec.inputs['Y'])
 t=n.new('ShaderNodeTexImage');t.name='568 actual daylight stone reflectance';t.image=albedo;t.extension='REPEAT';l.new(vec.outputs[0],t.inputs[0])
 sc=n.new('ShaderNodeVectorMath');sc.operation='SCALE';sc.inputs['Scale'].default_value=2.;l.new(t.outputs['Color'],sc.inputs[0]);mix=n.new('ShaderNodeMixRGB');mix.name='568 material style multiplier';mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.90;l.new(old,mix.inputs[1]);l.new(sc.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],b.inputs['Base Color'])
 h=n.new('ShaderNodeTexImage');h.name='568 actual seam shallow height';h.image=height;h.extension='REPEAT';l.new(vec.outputs[0],h.inputs[0]);bump=n.new('ShaderNodeBump');bump.name='568 shallow stone joints';bump.inputs['Strength'].default_value=.72;bump.inputs['Distance'].default_value=.012;l.new(h.outputs['Color'],bump.inputs['Height'])
 if b.inputs['Normal'].is_linked:l.new(b.inputs['Normal'].links[0].from_socket,bump.inputs['Normal'])
 l.new(bump.outputs[0],b.inputs['Normal']);rows.append({'tile':tile,'repeatWidthM':extU/5,'sourceMaterialExtentM':[extU,W]})
rep={'materials':rows,'textureSize':r['textureSize'],'replacedGenericGrain':True,'limits':'2019 CC0 source relative material detail and narrow physical grout. Existing 2026 stripe pattern and geometry remain; unmeasured tile phase approximate. Actual reference/translated eye renders required.'};(p/'commons-paving-568-scene-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-568-commons-paving-candidate.blend'))
