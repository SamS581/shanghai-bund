"""Dusk northern missing construction tower: fixed volumetric context, photo-supported
visible faces and inferred unobserved sides/base. Decorative roof cranes as visual silhouettes
only. Reserve57 and new source45 east excluded from fitting and baking."""
import bpy,json,numpy as np,time,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-construction-1951';A=J/'signal-reintegrated-context-1941';W=J/'signal-north-water-1951';G=json.load(open(O/'construction-tower-volume-public.json'));B=json.load(open(O/'construction-face-bake-public.json'))
s=bpy.context.scene;c=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
def setcam(q):
 c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=q['W'];s.render.resolution_y=q['H'];c.data.lens=36*q['F']/q['W']
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
rep={'limits':'Training triangulated visible plane and regularized visual box. Native multi-view photo textures frozen to front/side at dusk. Hidden backside, lower mass and roof crane silhouettes inferred, visual only. No real-world surveyed identity or construction engineering. No reserve fit. No walk geometry changed.','views':[],'objects':[]}
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t});(O/'construction-render-public.json').write_text(json.dumps(rep,indent=2))
Q57=json.load(open(A/'north-context-reserve57-public.json'));Q45=next(q for q in json.load(open(W/'water-extra-cameras-public.json')) if q['row']==45)
# Dusk baseline row57 already exact current scene. New independent east source45 full baseline.
setcam(Q45);render('source45-baseline')
C=np.array(G['centerXYZ']);S=np.array(G['sideXYZ']);N=np.array(G['inwardXYZ']);L=np.array(G['frontLeftXYZ']);R=np.array(G['frontRightXYZ']);FR=np.array(G['farRightXYZ']);FL=L+N*G['inferredDepthM'];top=C[1];low=G['lowerVisibleY'];base=-3.4
def mat_photo(name,file):
 m=bpy.data.materials.new(name);m.use_nodes=True;nn=m.node_tree.nodes;ll=m.node_tree.links;b=nn.get('Principled BSDF');b.inputs['Roughness'].default_value=.66;b.inputs['Metallic'].default_value=.04
 tex=nn.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(file),check_existing=True);tex.interpolation='Linear';tex.extension='EXTEND';tex.image.pack()
 ll.new(tex.outputs['Color'],b.inputs['Base Color']);e=nn.new('ShaderNodeEmission');ll.new(tex.outputs['Color'],e.inputs['Color']);e.inputs['Strength'].default_value=1.0
 mix=nn.new('ShaderNodeMixShader');mix.inputs[0].default_value=.84;ll.new(b.outputs['BSDF'],mix.inputs[1]);ll.new(e.outputs[0],mix.inputs[2]);ll.new(mix.outputs[0],nn.get('Material Output').inputs['Surface']);return m
def mat_plain(name,col,rough=.68):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;return m
Fmat=mat_photo('1952 dusk fixed visible tower front',O/'construction-front-atlas-private.png');Smat=mat_photo('1952 dusk fixed visible tower side',O/'construction-side-atlas-private.png')
fallback=mat_plain('1952 inferred hidden tower cladding',(.12,.145,.18));foundation=mat_plain('1952 inferred lower context base',(.11,.13,.16));roofmat=mat_plain('1952 muted roof construction deck',(.15,.166,.176));crane=mat_plain('1952 visual nonfunctional crane steel',(.16,.12,.11),.65)
def at(P,y):
 Z=np.array(P);Z[1]=y;return Z
# Single solid closed building mesh. Visible face UVs fixed on actual world geometry.
v=[at(P,y) for y in [base,low,top] for P in [L,R,FR,FL]]
faces=[(0,3,2,1),(8,9,10,11),(4,5,9,8),(5,6,10,9),(6,7,11,10),(7,4,8,11),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
m=bpy.data.meshes.new('1952 north construction closed mass');m.from_pydata([w(p) for p in v],[],faces);m.update();o=bpy.data.objects.new('1952 north construction bounded photographic volume',m);s.collection.objects.link(o)
for a in [Fmat,Smat,fallback,foundation,roofmat]:m.materials.append(a)
uv=m.uv_layers.new(name='fixed train-projected face UV')
for idx,p in enumerate(m.polygons):
 p.material_index={0:3,1:4,2:0,3:1,4:2,5:2}.get(idx,3)
 if idx in [2,3]:
  for loop,xy in zip(p.loop_indices,[(0,0),(1,0),(1,1),(0,1)]):uv.data[loop].uv=xy
# Roof crane silhouettes: actual photos show two slim masts and diagonal jibs.
# Height and proportions estimated from observed image scale, not engineering detail.
def beam(a,b,rad,material,label):
 A=w(a);B=w(b);d=B-A
 if d.length<1e-4:return
 bpy.ops.mesh.primitive_cylinder_add(vertices=8,radius=rad,depth=d.length,location=(A+B)/2);ob=bpy.context.object;ob.name=label;ob.rotation_euler=d.to_track_quat('Z','Y').to_euler();ob.data.materials.append(material);return ob
def crane_vis(origin,h,reach,sgn):
 origin=np.array(origin);T=origin+[0,h,0]
 beam(origin,T,.73,crane,'1952 inferred roof silhouette vertical')
 end=T+S*reach*sgn+[0,8,0];beam(T,end,.55,crane,'1952 inferred roof silhouette angled jib')
 lower=T-[0,2.8,0];beam(lower,end-[0,2.8,0],.33,crane,'1952 inferred roof silhouette lower chord')
 for k in [.2,.4,.6,.8]:
  u=T+(end-T)*k;beam(u,u-[0,2.8,0],.19,crane,'1952 inferred roof silhouette visual lattice')
 beam(T,T-S*reach*sgn*.23+[0,2,0],.51,crane,'1952 inferred roof silhouette rear jib')
 # Hanging line is merely an observed visual detail, approximate.
 beam(end,end-[0,11,0],.09,crane,'1952 inferred roof silhouette hanging line')
crane_vis(R+N*G['inferredDepthM']*.28-S*5,57,40,-1)
crane_vis(L+S*13+N*G['inferredDepthM']*.4,37,28,-1)
rep['geometry']={'bodyFaces':len(m.polygons),'bodyVertices':len(m.vertices),'heightTopY':top,'lowerVisibleY':low,'inferredBottomY':base,'visibleTextureSupport':B['surfaces'],'meshSHA256':hashlib.sha256(np.asarray([tuple(x.co) for x in m.vertices],dtype='<f4').tobytes()+np.asarray([i for p in m.polygons for i in p.vertices],dtype='<i4').tobytes()).hexdigest(),'materialMode':'fixed source photometric texture on solid 3D faces; 84% baked appearance at dusk with diffuse component; hidden volumes estimated'}
rep['objects']=[ob.name for ob in s.objects if ob.name.startswith('1952 north construction') or ob.name.startswith('1952 inferred roof silhouette')]
bpy.context.view_layer.update();setcam(Q57);render('source57-construction');setcam(Q45);render('source45-construction')
# Actual translated north-facing walking eye on raised scene geometry.
path=bpy.data.objects['1656 upper path scoped to fitted landward edge'];xz=np.array([192.,504.]);iv=path.matrix_world.inverted();ok,p,no,ix=path.ray_cast(iv@w([xz[0],10,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok
eye=np.array([xz[0],float((path.matrix_world@p).z)+1.65,xz[1]])
# Looking toward northern skyline and tower (not a close zoom).
f=np.array([.17,.025,-.985]);c.location=w(eye);c.rotation_euler=(w(eye+25*f)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;render('eye-northern-river')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-construction-1952.blend'))
