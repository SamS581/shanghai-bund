"""Refine day sky/physical water and night window distribution after
actual CP838 previews. Same selected geometry; no source texture from
day/night images, only measured sky reference and estimated illumination.
"""
import bpy,numpy as np,json,time,sys
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-time-of-day-refine-1694';O.mkdir(exist_ok=True)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ('day','night')
s=bpy.context.scene;cam=s.camera
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def lin(c):c=np.asarray(c,dtype=float)/255;return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
# Remove inherited self-illumination on physical water in alternate modes.
water=[]
for m in bpy.data.materials:
 if 'Huangpu' not in m.name or not m.use_nodes:continue
 for q in m.node_tree.nodes:
  if q.bl_idname=='ShaderNodeBsdfPrincipled':
   for v in list(q.inputs['Emission Strength'].links):m.node_tree.links.remove(v)
   q.inputs['Emission Strength'].default_value=0.;water.append(m.name)
if mode=='day':
 # Actual nearby clear day sky encoded RGB [172,202,223]. Use source-shaped
 # angular gradient without clipping Nishita light radiance to screen white.
 N=s.world.node_tree.nodes;L=s.world.node_tree.links;bg=next(q for q in N if q.type=='BACKGROUND')
 for li in list(bg.inputs['Color'].links):L.remove(li)
 tc=N.new('ShaderNodeTexCoord');sp=N.new('ShaderNodeSeparateXYZ');L.new(tc.outputs['Normal'],sp.inputs['Vector']);abs0=N.new('ShaderNodeMath');abs0.operation='ABSOLUTE';L.new(sp.outputs['Z'],abs0.inputs[0]);ramp=N.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=0.;ramp.color_ramp.elements[0].color=(*lin([212,226,232]),1);ramp.color_ramp.elements[1].position=.65;ramp.color_ramp.elements[1].color=(*lin([128,185,222]),1);el=ramp.color_ramp.elements.new(.27);el.color=(*lin([172,202,223]),1);L.new(abs0.outputs[0],ramp.inputs[0]);L.new(ramp.outputs[0],bg.inputs['Color']);bg.inputs['Strength'].default_value=1.
 for o in s.objects:
  if o.type=='LIGHT' and o.data.type=='SUN' and o.name.startswith('1693'):o.data.energy=2.5
 rows=[]
else:
 rows=[]
 # Replace solid blue facade emission with a physical window grid mask.
 # Specific window program is inferred, sparse occupied office patterns.
 for m in bpy.data.materials:
  name=m.name.lower()
  if not m.use_nodes or not any(z in name for z in ['1672 projected 407 east dusk context','1672 projected 407 east dusk measured eastfacade','1672 projected 407 east dusk measured upperlandmarks']):continue
  n=m.node_tree.nodes;l=m.node_tree.links
  def mathf(op,a,b=None):
   q=n.new('ShaderNodeMath');q.operation=op
   if hasattr(a,'bl_idname'):l.new(a,q.inputs[0])
   else:q.inputs[0].default_value=a
   if b is not None:
    if hasattr(b,'bl_idname'):l.new(b,q.inputs[1])
    else:q.inputs[1].default_value=b
   return q.outputs[0]
  g=n.new('ShaderNodeNewGeometry');pos=n.new('ShaderNodeSeparateXYZ');normal=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],pos.inputs[0]);l.new(g.outputs['Normal'],normal.inputs[0])
  # Facade horizontal position along dominant surface axis.
  choose=mathf('GREATER_THAN',mathf('ABSOLUTE',normal.outputs['X']),mathf('ABSOLUTE',normal.outputs['Y']));h=mathf('ADD',mathf('MULTIPLY',pos.outputs['X'],mathf('SUBTRACT',1.,choose)),mathf('MULTIPLY',pos.outputs['Y'],choose))
  hu=mathf('DIVIDE',h,2.8);vu=mathf('DIVIDE',pos.outputs['Z'],3.7);hf=mathf('FRACT',hu);vf=mathf('FRACT',vu)
  wm=mathf('MULTIPLY',mathf('MULTIPLY',mathf('GREATER_THAN',hf,.15),mathf('LESS_THAN',hf,.79)),mathf('MULTIPLY',mathf('GREATER_THAN',vf,.18),mathf('LESS_THAN',vf,.77)))
  grid=n.new('ShaderNodeVectorMath');grid.operation='MULTIPLY';grid.inputs[1].default_value=(1/2.8,1/2.8,1/3.7);l.new(g.outputs['Position'],grid.inputs[0]);fl=n.new('ShaderNodeVectorMath');fl.operation='FLOOR';l.new(grid.outputs['Vector'],fl.inputs[0]);noise=n.new('ShaderNodeTexWhiteNoise');l.new(fl.outputs[0],noise.inputs['Vector']);lit=mathf('GREATER_THAN',noise.outputs['Value'],.73);strength=mathf('MULTIPLY',mathf('MULTIPLY',wm,lit),mathf('ADD',.65,mathf('MULTIPLY',noise.outputs['Value'],.85)))
  color=n.new('ShaderNodeMixRGB');color.inputs[1].default_value=(.93,.58,.27,1);color.inputs[2].default_value=(.48,.70,.92,1);l.new(noise.outputs['Value'],color.inputs[0])
  for bs in n:
   if bs.bl_idname!='ShaderNodeBsdfPrincipled':continue
   for key in ['Emission Strength','Emission Color']:
    for li in list(bs.inputs[key].links):l.remove(li)
   l.new(strength,bs.inputs['Emission Strength']);l.new(color.outputs[0],bs.inputs['Emission Color'])
  m.cycles.emission_sampling='NONE';rows.append(m.name)
 # Pearl Tower structural material is not a solid pink screen; banded
 # inferred monument lighting modulates the source-informed color.
 for m in bpy.data.materials:
  if not m.use_nodes or '1672 projected 407 east dusk pearl' not in m.name.lower():continue
  n=m.node_tree.nodes;l=m.node_tree.links;g=n.new('ShaderNodeNewGeometry');sp=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],sp.inputs[0]);scale=n.new('ShaderNodeMath');scale.operation='MULTIPLY';scale.inputs[1].default_value=.085;l.new(sp.outputs['Z'],scale.inputs[0]);sin=n.new('ShaderNodeMath');sin.operation='SINE';l.new(scale.outputs[0],sin.inputs[0]);abs0=n.new('ShaderNodeMath');abs0.operation='ABSOLUTE';l.new(sin.outputs[0],abs0.inputs[0]);mx=n.new('ShaderNodeMixRGB');mx.inputs[1].default_value=(.04,.28,.95,1);mx.inputs[2].default_value=(.88,.05,.32,1);l.new(abs0.outputs[0],mx.inputs[0])
  for bs in n:
   if bs.bl_idname=='ShaderNodeBsdfPrincipled':
    for li in list(bs.inputs['Emission Color'].links):l.remove(li)
    l.new(mx.outputs[0],bs.inputs['Emission Color']);bs.inputs['Emission Strength'].default_value=.25
report={'mode':mode,'waterEmissionDisabled':sorted(set(water)),'nightSparseWindowMaterials':rows,'limits':'Reference-informed physical alternate illumination, still inferred exterior appearance. Actual same-date day sky RGB shape; no calibrated alternate source texture. Night coherent sparse window patterns and dark physical river, not exact lighting program.'}
(O/f'{mode}-refinement-public.json').write_text(json.dumps(report,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-compact-{mode}-refined-1694.blend'))
# Actual two eye-level preview views.
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);east=np.array(cfg['targetXYZ'])-c0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=True
report['actualViews']=[]
for label,fw in [('east',east),('west',np.array([-25.,-2.,5.]))]:
 cam.location=w(c0);cam.rotation_euler=(w(c0+fw)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'{mode}-{label}-preview.png');st=time.time();bpy.ops.render.render(write_still=True);report['actualViews'].append({'view':label,'seconds':time.time()-st});(O/f'{mode}-refinement-public.json').write_text(json.dumps(report,indent=2))
