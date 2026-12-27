"""Separate material-only and bounded terminal-geometry trials, source-only
appearance evidence; preserve the verified stair closure, upper bypass and route."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-stair-terminal-candidate-1746';O=J/'signal-stair-terminal-render-1746';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera;st=bpy.data.objects['1742 source-constrained long recessed stair and guard'];ag=json.load(open(A/'terminal-refinement-public.json'));fm=json.load(open(A/'floor-material-public.json'));prior=list(st.data.materials)
assert len(prior)==10
rep={'limits':'Local material appearance from native training photo paver size/color; weathered pale terminal block candidate has significant reserved-view corner errors, isolated comparison required. Preserve actual prior closure solid and do not open/change navigation.','actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
# Replace material slot2 lower corridor only. UVs from candidate metric s/t.
m=prior[2].copy();m.name='1746 lower corridor staggered bluegray small granite';n=m.node_tree.nodes;n.clear();l=m.node_tree.links
out=n.new('ShaderNodeOutputMaterial');p=n.new('ShaderNodeBsdfPrincipled');p.inputs['Roughness'].default_value=.84
def sv(k,v):
 if isinstance(v,(float,int)):k.default_value=v
 else:l.new(v,k)
def mn(op,x,y=None):
 a=n.new('ShaderNodeMath');a.operation=op;sv(a.inputs[0],x)
 if y is not None:sv(a.inputs[1],y)
 return a.outputs[0]
uv=n.new('ShaderNodeUVMap');uv.uv_map='1742 physical metric stair UV';sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0])
U=mn('DIVIDE',sep.outputs[0],.30);row=mn('FLOOR',U);V=mn('ADD',mn('DIVIDE',sep.outputs[1],.60),mn('MULTIPLY',mn('MODULO',row,2.),.5));col=mn('FLOOR',V);fs=mn('FRACT',U);ft=mn('FRACT',V)
vec=n.new('ShaderNodeCombineXYZ');l.new(row,vec.inputs[0]);l.new(col,vec.inputs[1]);rnd=n.new('ShaderNodeTexWhiteNoise');rnd.noise_dimensions='3D';l.new(vec.outputs[0],rnd.inputs['Vector']);r=n.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.136,.169,.205,1);r.color_ramp.elements[1].color=(.224,.251,.303,1);l.new(rnd.outputs['Value'],r.inputs[0])
geo=n.new('ShaderNodeNewGeometry');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=155;noise.inputs['Detail'].default_value=2.;l.new(geo.outputs['Position'],noise.inputs['Vector']);grain=n.new('ShaderNodeMixRGB');grain.blend_type='MULTIPLY';grain.inputs[0].default_value=.18;l.new(r.outputs['Color'],grain.inputs[1]);l.new(noise.outputs['Color'],grain.inputs[2])
edge=mn('MINIMUM',mn('MULTIPLY',mn('MINIMUM',fs,mn('SUBTRACT',1.,fs)),.30),mn('MULTIPLY',mn('MINIMUM',ft,mn('SUBTRACT',1.,ft)),.60));gap=mn('LESS_THAN',edge,.004);mix=n.new('ShaderNodeMixRGB');l.new(gap,mix.inputs[0]);l.new(grain.outputs[0],mix.inputs[1]);mix.inputs[2].default_value=(.07,.08,.08,1);l.new(mix.outputs[0],p.inputs['Base Color'])
b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.55;b.inputs['Distance'].default_value=.002;l.new(mn('MULTIPLY',mn('SUBTRACT',1.,gap),mn('ADD',.75,mn('MULTIPLY',noise.outputs['Fac'],.25))),b.inputs['Height']);l.new(b.outputs[0],p.inputs['Normal']);l.new(p.outputs[0],out.inputs['Surface'])
rail=prior[6].copy();rail.name='1746 source-informed bright brushed steel divider';pr=next(x for x in rail.node_tree.nodes if x.type=='BSDF_PRINCIPLED');pr.inputs['Base Color'].default_value=(.64,.66,.67,1);pr.inputs['Metallic'].default_value=.90;pr.inputs['Roughness'].default_value=.26
st.data.materials[2]=m;st.data.materials[6]=rail
# Actual local reserved cameras match CP867.
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');Cs=D['C'];fr=json.load(open(J/'signal-upper-paving-material-1735/owner-material-public-metadata.json'))['worldFrame'];o=np.array(fr['originXZ']);a=np.array(fr['alongSouthAxisXZ']);c=np.array(fr['crossRiverAxisXZ']);x,z=o+19*a-4.8*c;target=[x,-2.8,z]
def render(i,label):
 cam.location=w(Cs[i]);cam.rotation_euler=(w(target)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;s.render.resolution_x=900;s.render.resolution_y=650;s.render.filepath=str(O/(f'reserve{i}-{label}.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'camera':i,'variant':label,'seconds':time.time()-t});(O/'terminal-render-public.json').write_text(json.dumps(rep,indent=2))
for i in [69,70]:render(i,'floor-rail-only')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-floor-rail-candidate-1746.blend'))
# Geometry branch only after the actual material test. Exact guard-only face mask.
mask=np.load(A/'old-terminal-guards-only-removal-recipe.npz')['keepFaces'];base=np.load(J/'signal-recessed-stair-candidate-1739/recessed-stair-physical-candidate.npz')
assert len(st.data.polygons)==len(mask)==len(base['F'])
actual=np.array([p.vertices[:]for p in st.data.polygons]);assert np.array_equal(actual,base['F'])
assert int((~mask).sum())==360
old=st.data;mesh=bpy.data.meshes.new('1746 original stair minus exact old terminal guard faces');mesh.from_pydata([v.co[:]for v in old.vertices],[],base['F'][mask].tolist());mesh.update()
for z in old.materials:mesh.materials.append(z)
mesh.polygons.foreach_set('material_index',base['M'][mask].astype(np.int32));uv=mesh.uv_layers.new(name='1742 physical metric stair UV');uv.data.foreach_set('uv',base['UV'][mask].astype(np.float32).ravel());st.data=mesh
mats=[]
for b in json.load(open(A/'materials-public.json'))['materials']:
 z=bpy.data.materials.new('1746 terminal '+b['name']);z.use_nodes=True;pr=next(x for x in z.node_tree.nodes if x.type=='BSDF_PRINCIPLED');pr.inputs['Base Color'].default_value=(*b['baseColor'],1);pr.inputs['Roughness'].default_value=b['roughness'];pr.inputs['Metallic'].default_value=b['metallic'];mats.append(z)
for name in ['terminal-inner-cap-block-candidate','terminal-broad-coping-candidate']:
 d=np.load(A/(name+'.npz'));me=bpy.data.meshes.new('1746 '+name);me.from_pydata([tuple(w(v))for v in d['V']],[],d['F'].tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',d['M'].astype(np.int32));obj=bpy.data.objects.new(me.name,me);s.collection.objects.link(obj)
rep['oldTerminalGuardFacesRemoved']=360;rep['closureSolidRetained']=True
for i in [69,70]:render(i,'terminal-geometry')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-terminal-geometry-candidate-1746.blend'))
