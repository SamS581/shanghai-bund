"""Physical river reflectance screening using actual 3D skyline reflection.
No source pixels projected onto the water. Fit only actual source65,
reserve62/70 for native quality later. All variants use same camera, geometry
and sample count; material change is exclusive to Huangpu water.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-water-reflection-1689';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
terrain=bpy.data.objects['1656 continuous graded mapped terrain'];slot=[i for i,m in enumerate(terrain.data.materials)if m and 'Huangpu water' in m.name]
assert len(slot)==1;idx=slot[0];old=terrain.data.materials[idx];print('WATER',old.name,'bounces',s.cycles.max_bounces,s.cycles.glossy_bounces,flush=True)
variants=[('baseline',None),('micro-ripple',{'rough':.065,'base':(.022,.033,.039),'coarse':(.44,.10,.06),'fine':(4.2,.24,.014),'stretch':(1.35,.50,1)}),('glancing-gloss',{'rough':.028,'base':(.016,.023,.029),'coarse':(.44,.08,.05),'fine':(6.0,.17,.010),'stretch':(1.3,.44,1)}),('satin-ripple',{'rough':.11,'base':(.027,.039,.046),'coarse':(.6,.18,.075),'fine':(5.2,.28,.017),'stretch':(1.7,.62,1)})]
mats={}
def create(params,name):
 m=old.copy();m.name='1689 physical Huangpu '+name;m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=next(x for x in n if x.bl_idname=='ShaderNodeBsdfPrincipled')
 for k in ('Base Color','Roughness','Normal','Metallic','IOR'):
  for li in list(b.inputs[k].links):l.remove(li)
 b.inputs['Base Color'].default_value=(*params['base'],1);b.inputs['Roughness'].default_value=params['rough'];b.inputs['Metallic'].default_value=0.;b.inputs['IOR'].default_value=1.333;b.inputs['Specular IOR Level'].default_value=.5
 g=n.new('ShaderNodeNewGeometry');sc=n.new('ShaderNodeVectorMath');sc.operation='MULTIPLY';sc.inputs[1].default_value=params['stretch'];l.new(g.outputs['Position'],sc.inputs[0])
 prev=None
 for scale,strength,dist in (params['coarse'],params['fine']):
  noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=scale;noise.inputs['Detail'].default_value=2.;noise.inputs['Roughness'].default_value=.48;l.new(sc.outputs['Vector'],noise.inputs[0]);bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=dist;bump.inputs['Strength'].default_value=strength;l.new(noise.outputs['Fac'],bump.inputs['Height'])
  if prev is not None:l.new(prev,bump.inputs['Normal'])
  prev=bump.outputs[0]
 l.new(prev,b.inputs['Normal']);return m
for name,params in variants:
 mats[name]=old if params is None else create(params,name)
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=8;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
# Keep actual projected surfaces and illumination unchanged, but permit
# physically meaningful first glossy bounce if old render was restrictive.
# The baseline runs same bounce settings for fair screening.
s.cycles.max_bounces=max(4,s.cycles.max_bounces);s.cycles.glossy_bounces=max(2,s.cycles.glossy_bounces)
# Large CPU-only environment importance-map peak previously caused OOM.
# Bound map resolution and texture memory for screening; the original
# shading settings are restored in the packed scene. West landmark objects
# are behind these eastward rays; suppress only these for preview.
old_sampling=s.world.cycles.sampling_method;old_map=s.world.cycles.sample_map_resolution;old_tree=s.cycles.use_light_tree;old_simplify=s.render.use_simplify;old_limit=s.cycles.texture_limit_render
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
hidden=[]
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):
  ob.hide_render=True;hidden.append(ob)

rows=[]
for name,params in variants:
 terrain.data.materials[idx]=mats[name];cam.location=w(C[65]);cam.rotation_euler=(w(C[65]+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'source65-{name}-preview.png');st=time.time();bpy.ops.render.render(write_still=True);rows.append({'variant':name,'parameters':params,'seconds':time.time()-st})
 (O/'water-reflection-screen-public.json').write_text(json.dumps({'fitCamera':65,'reserveCameras':[62,70],'terrain':terrain.name,'waterMaterialSlot':idx,'maxBounces':s.cycles.max_bounces,'glossyBounces':s.cycles.glossy_bounces,'variants':rows,'screeningBehindCameraObjectsSuppressed':len(hidden),'screeningWorldMapResolution':512,'screeningTextureLimit':1024,'limits':'Physically shaded opaque turbid river surface; reflection from real modeled skyline, not a photographic reflective plane. Inferred ripple amplitudes/wind. Low-resolution screen only.'},indent=2))
# Save with baseline restored so candidate choice must be explicit.
terrain.data.materials[idx]=old;s.render.use_persistent_data=False
for ob in hidden:ob.hide_render=False
s.world.cycles.sampling_method=old_sampling;s.world.cycles.sample_map_resolution=old_map;s.cycles.use_light_tree=old_tree;s.render.use_simplify=old_simplify;s.cycles.texture_limit_render=old_limit
for name,m in mats.items():m.use_fake_user=True
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-water-variants-1689.blend'))
