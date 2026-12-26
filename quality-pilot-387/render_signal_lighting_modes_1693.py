"""Actual source-informed morning and night relighting prototypes of the
same west-bank Signal starting-area geometry. No exact night texture or
measured exposure claimed. Dusk source radiance becomes approximate diffuse
surface reflectance (not simply an emissive recolor); actual geometry kept.
"""
import bpy,numpy as np,json,math,sys,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-day-night-source-audit-1689';O=J/'signal-time-of-day-1693';O.mkdir(exist_ok=True)
mode=(sys.argv[sys.argv.index('--')+1]if '--' in sys.argv else 'day');assert mode in ('day','night')
s=bpy.context.scene;cam=s.camera
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);east=np.array(cfg['targetXYZ'])-c0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def lin(c):c=np.asarray(c,dtype=float)/255;return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
# Disable all original dusk lights; explicit new time-specific sky/lights.
oldLights=[]
for o in s.objects:
 if o.type=='LIGHT' and not o.hide_render:o.hide_render=True;oldLights.append(o.name)
world=bpy.data.worlds.new('1693 '+mode+' source-informed physical sky');world.use_nodes=True;n=world.node_tree.nodes;l=world.node_tree.links;bg=n.get('Background');out=n.get('World Output');s.world=world
lights=[]
if mode=='day':
 # Same-date solar direction for 2026-11-20 09:03 local, 31.23485°N.
 solar=json.load(open(A/'same-date-solar-reference-public.json'));az=math.radians(138.0807);alt=math.radians(26.8187);sunDir=Vector((math.cos(alt)*math.sin(az),math.cos(alt)*math.cos(az),math.sin(alt)))
 sky=n.new('ShaderNodeTexSky');sky.sky_type='NISHITA';sky.sun_disc=False;sky.sun_elevation=alt;sky.sun_rotation=math.atan2(sunDir.y,sunDir.x);sky.altitude=.015;sky.air_density=1.;sky.dust_density=1.2;sky.ozone_density=1.;l.new(sky.outputs['Color'],bg.inputs['Color']);bg.inputs['Strength'].default_value=.45
 q=bpy.data.lights.new('1693 source-date morning directional sun','SUN');q.energy=2.4;q.angle=math.radians(.8);q.color=(1.,.91,.78);o=bpy.data.objects.new(q.name,q);s.collection.objects.link(o);o.rotation_euler=(-sunDir).to_track_quat('-Z','Y').to_euler();lights.append({'kind':'SUN','directionTowardSunBlender':list(sunDir),'energy':q.energy,'actualDateTime':'2026-11-20 09:03 China local'})
else:
 # Actual nearby night encoded sky upper ~14/13/17, lower haze ~36/35/41.
 # Vertical gradient is fitted appearance, not an exact night HDR capture.
 tc=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(tc.outputs['Normal'],sep.inputs[0]);abs0=n.new('ShaderNodeMath');abs0.operation='ABSOLUTE';l.new(sep.outputs['Z'],abs0.inputs[0]);ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=0.;ramp.color_ramp.elements[0].color=(*lin([36,36,42]),1);ramp.color_ramp.elements[1].position=.48;ramp.color_ramp.elements[1].color=(*lin([14,13,17]),1);l.new(abs0.outputs[0],ramp.inputs[0]);l.new(ramp.outputs[0],bg.inputs['Color']);bg.inputs['Strength'].default_value=.8
# Convert top-level projected photo-radiance emission to physically
# shaded approximate reflectance. Existing mask and depth gates remain.
converted=[];adjusted=[]
for m in list(bpy.data.materials):
 if not m.use_nodes:continue
 name=m.name.lower();n=m.node_tree.nodes;l=m.node_tree.links
 photo=any(k in name for k in ('1672 projected','1678 architecture','1688 landmark','1651 upper promenade observed','1637','1658','1656 jin yan building facade','1656 adjacent mapped building','1656 building west of kaishi','1651 source'))
 if photo:
  for e in list(n):
   if e.bl_idname!='ShaderNodeEmission' or not e.inputs['Color'].is_linked or not e.outputs[0].is_linked:continue
   src=e.inputs['Color'].links[0].from_socket;targets=[q.to_socket for q in e.outputs[0].links];col=n.new('ShaderNodeMixRGB');col.blend_type='MULTIPLY';col.inputs[0].default_value=1.;col.inputs[2].default_value=(.78,.78,.78,1);l.new(src,col.inputs[1]);p=n.new('ShaderNodeBsdfPrincipled');l.new(col.outputs[0],p.inputs['Base Color']);p.inputs['Roughness'].default_value=.35 if 'glass' in name or 'glaz' in name else .72;p.inputs['Metallic'].default_value=.12 if 'glass' in name else 0.
   for target in targets:l.new(p.outputs[0],target)
   n.remove(e);converted.append(m.name)
 # For existing modeled window/fixture emissions retain or adjust by role;
 # never treat all masonry as a glowing screen at night.
 for p in n:
  if p.bl_idname!='ShaderNodeBsdfPrincipled':continue
  if p.inputs['Emission Strength'].is_linked:continue
  st=p.inputs['Emission Strength'].default_value
  if mode=='day' and st>0:p.inputs['Emission Strength'].default_value=0.;adjusted.append(m.name)
  if mode=='night':
   if 'occupied' in name or 'warm interior' in name or 'warm evening window' in name or 'context glass curtainwall' in name or 'modeled windo' in name:
    p.inputs['Emission Strength'].default_value=max(st,.16);p.inputs['Emission Color'].default_value=(.74,.46,.22,1) if 'warm' in name or 'occupied' in name else (.35,.50,.72,1);adjusted.append(m.name)
   elif 'luminaire diffuser' in name or 'lamp shade' in name:
    p.inputs['Emission Strength'].default_value=max(st,3.5);p.inputs['Emission Color'].default_value=(1.,.88,.64,1);adjusted.append(m.name)
   elif 'projected' in name and 'pearl' in name:
    p.inputs['Emission Strength'].default_value=max(st,.20);p.inputs['Emission Color'].default_value=(.51,.12,.42,1);adjusted.append(m.name)
 m.cycles.emission_sampling='NONE'
if mode=='night':
 def light(name,loc,target,energy,color,kind='SPOT',size=.32,angle=60):
  q=bpy.data.lights.new(name,kind);q.energy=energy;q.color=color;o=bpy.data.objects.new(name,q);s.collection.objects.link(o);o.location=w(loc)
  if kind=='SPOT':q.spot_size=math.radians(angle);q.spot_blend=.65;q.shadow_soft_size=size;o.rotation_euler=(w(target)-o.location).to_track_quat('-Z','Y').to_euler()
  else:q.shadow_soft_size=size
  lights.append({'kind':kind,'name':name,'locXYZ':loc,'targetXYZ':target,'energy':energy,'inferred':True})
 # Existing local roadway fixtures: infer light emitters from their actual
 # mesh components' highest connected vertices, not invented lamp poles.
 ob=bpy.data.objects.get('1661 physically inferred local streetlight fixtures')
 if ob and ob.type=='MESH':
  me=ob.data;v=np.array([tuple(ob.matrix_world@q.co)for q in me.vertices]);maxz=float(v[:,2].max());bins={}
  for p in me.polygons:
   mt=me.materials[p.material_index]
   if mt and 'luminaire diffuser' in mt.name:
    c=v[list(p.vertices)].mean(0);key=tuple(np.round(c[:2]/1.5).astype(int));bins.setdefault(key,[]).append(c)
  for i,vv in enumerate(bins.values()):
   c=np.array(vv).mean(0);q=[float(c[0]),float(c[2]),float(-c[1])]
   if np.linalg.norm(np.array(q)[[0,2]]-c0[[0,2]])<90:
    light('1693 modeled fixture warm pool '+str(i),q,[q[0],q[1]-6,q[2]],1000.,(1.,.83,.62),'SPOT',.22,95)
 # Nearby actual night photos show amber historic exterior floodlighting.
 # These are plausible estimated wash locations, not actual surveyed fixtures.
 for i,z in enumerate([522.,544.,563.]):
  light('1693 inferred historic facade wash '+str(i),[175.,-2.0,z],[145.,9.,z],28000.,(1.,.59,.25),'SPOT',1.2,72)
 # A restrained inferred local area light helps visible dry stone, while
 # maintaining white directional pools instead of uniform illumination.
 q=bpy.data.lights.new('1693 inferred nearby promenade pool','AREA');q.energy=550.;q.color=(1.,.84,.64);q.shape='DISK';q.size=.5;o=bpy.data.objects.new(q.name,q);s.collection.objects.link(o);o.location=w([205.5,4.0,541.]);o.rotation_euler=(0.,0.,0.);lights.append({'kind':'AREA','locXYZ':[205.5,4.,541.],'energy':550.,'inferred':True})
s.view_settings.view_transform='Standard';s.view_settings.exposure=0.;s.view_settings.gamma=1.
report={'mode':mode,'sourceEvidence':'CP834 nearby actual six night and six day photos; no camera pose or direct texture projection for alternate light','convertedProjectedRadianceMaterials':sorted(set(converted)),'emissionAdjustedMaterials':sorted(set(adjusted)),'disabledDuskLights':oldLights,'explicitLights':lights,'limits':'Same physical geometry and existing mask/depth gates. Source dusk radiance approximates diffuse reflectance in alternate illumination; material albedo not photometrically recovered. Day sun real same-date direction; night lamps and architecture wash approximate, not surveyed exact fixtures or a verified city lighting program. Actual 3D preview, not concept art.'};(O/f'{mode}-lighting-public.json').write_text(json.dumps(report,indent=2))
# Pack candidate before camera-local reduction used only for test renders.
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-compact-{mode}-lighting-1693.blend'))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=True
report['actualPreviewViews']=[]
for label,fw in [('east-walk',east),('west-walk',np.array([-25.,-2.,5.])),('north-walk',np.array([-.15,0.,-1.]))]:
 cam.location=w(c0);cam.rotation_euler=(w(c0+fw)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'{mode}-{label}-preview.png');st=time.time();bpy.ops.render.render(write_still=True);report['actualPreviewViews'].append({'view':label,'seconds':time.time()-st});(O/f'{mode}-lighting-public.json').write_text(json.dumps(report,indent=2))
