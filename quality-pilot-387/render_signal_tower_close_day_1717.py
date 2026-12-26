"""Conservative signal tower corrected east annex and observed close PBR material candidate.
Actual full-context comparisons; no source imagery is fetched or published here."""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-tower-daylight-candidate-1709';O=J/'signal-tower-close-day-1717';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
obj=bpy.data.objects['1651 Signal Tower source-constrained'];old=obj.data;orig=np.load(A/'geometry-recovery-private/gutzlaff-signal-mesh.npz');new=np.load(A/'signal-east-annex-corrected-v1-private.npz');v=new['vertices'];f=new['triangles'];mid=new['material_ids'].copy();prefix,suffix=11656,39753
assert len(old.polygons)==len(orig['triangles'])
actual_v=np.array([p.co[:] for p in old.vertices])
orig_v=orig['vertices'][:,[0,2,1]]*[1,-1,1]
assert np.max(np.abs(actual_v-orig_v))<1e-4, float(np.max(np.abs(actual_v-orig_v)))
old_m=np.array([p.material_index for p in old.polygons]);mid[:prefix]=old_m[:prefix];mid[-suffix:]=old_m[-suffix:]
# Preserve any prior material overrides also for byte-identical triangles inside the changed region.
def key(v0,f0):return tuple(np.round(v0[f0].reshape(-1),5))
matches={key(orig['vertices'],orig['triangles'][i]):old_m[i] for i in range(prefix,len(old_m)-suffix)}
for i in range(prefix,len(mid)-suffix):mid[i]=matches.get(key(v,f[i]),mid[i])
mesh=bpy.data.meshes.new('1710 conservatively recentered east bays');mesh.from_pydata([(float(x),-float(z),float(y))for x,y,z in v],[],f.tolist());mesh.update()
for m in old.materials:mesh.materials.append(m)
for p,k in zip(mesh.polygons,mid):p.material_index=int(k)
oldm=list(old.materials);newm=[]
for m in oldm:newm.append(m.copy())
C=Vector((152.8409565,-495.9301533,-5.560291));D=Vector((.59089635,-.80674749,0));E=Vector((.80674749,.59089635,0))
def matmap(i,name,repeat,bumpdist):
 m=newm[i];m.name='1710 source-informed '+m.name;m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links;b=next(n for n in N if n.type=='BSDF_PRINCIPLED')
 geo=N.new('ShaderNodeNewGeometry');sub=N.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';L.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=C
 def dot(vec,axis):
  n=N.new('ShaderNodeVectorMath');n.operation='DOT_PRODUCT';L.new(vec,n.inputs[0]);n.inputs[1].default_value=axis;return n.outputs['Value']
 def math(op,v,k):
  n=N.new('ShaderNodeMath');n.operation=op;L.new(v,n.inputs[0]);n.inputs[1].default_value=k;return n.outputs[0]
 u0=dot(sub.outputs[0],D);u1=dot(sub.outputs[0],E);normal=math('ABSOLUTE',dot(geo.outputs['Normal'],E),0);select=math('GREATER_THAN',normal,.7071)
 mix=N.new('ShaderNodeMixRGB');L.new(select,mix.inputs[0]);L.new(u1,mix.inputs[1]);L.new(u0,mix.inputs[2]);u=math('DIVIDE',mix.outputs[0],repeat[0]);vv=math('DIVIDE',dot(sub.outputs[0],Vector((0,0,1))),repeat[1])
 coord=N.new('ShaderNodeCombineXYZ');L.new(u,coord.inputs['X']);L.new(vv,coord.inputs['Y'])
 def img(suffix,cs):
  n=N.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(A/(name+'-'+suffix+'-private.png')),check_existing=True);n.image.colorspace_settings.name=cs;n.extension='REPEAT';L.new(coord.outputs[0],n.inputs[0]);return n
 L.new(img('basecolor','sRGB').outputs['Color'],b.inputs['Base Color']);L.new(img('roughness','Non-Color').outputs['Color'],b.inputs['Roughness'])
 bump=N.new('ShaderNodeBump');bump.inputs['Distance'].default_value=bumpdist;bump.inputs['Strength'].default_value=.72;L.new(img('height','Non-Color').outputs['Color'],bump.inputs['Height']);L.new(bump.outputs['Normal'],b.inputs['Normal'])
for i,k,r,bt in [(0,'pale-masonry',(.68,.22),.00085),(1,'red-ceramic-brick',(.68,.22),.0012),(2,'pale-moulded-stone',(.68,.24),.0006),(10,'red-ceramic-brick',(.68,.22),.0012)]:matmap(i,k,r,bt)
# Shaft uses measured pale color only, not invented weathered relief.
b=next(n for n in newm[7].node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(.746,.730,.666,1)
# Full-context exterior diagnostic alt positions were physical first-hit audited in CP855.
obj.data=mesh
for i,m in enumerate(oldm):mesh.materials[i]=m
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.render.use_persistent_data=False
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
report=json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-public.json'));cams={q['name']:q for q in report['cameraDiagnostics'] if 'target'in q}
rep={'limits':'Geometry-only selected annex in all variants; close door and mapped footway are exterior diagnostic cameras with real scene ground and first-hit tower roof/wall, not exact recovered photographic poses and not access claims. Material albedo and world diffuse multiplier inferred. Only sky illumination strength changes, camera and glossy sky remain previous matched source.','lights':[{'name':o.name,'kind':o.data.type,'energy':o.data.energy}for o in s.objects if o.type=='LIGHT'and not o.hide_render],'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def look(C,T,W,H,lens):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=W;s.render.resolution_y=H
N=s.world.node_tree.nodes;L=s.world.node_tree.links;bg=next(n for n in N if n.type=='BACKGROUND');oldStrength=bg.inputs['Strength'].default_value;lp=N.new('ShaderNodeLightPath');gate=N.new('ShaderNodeMath');gate.operation='MAXIMUM';L.new(lp.outputs['Is Camera Ray'],gate.inputs[0]);L.new(lp.outputs['Is Glossy Ray'],gate.inputs[1]);gain=N.new('ShaderNodeMixRGB');gain.inputs[1].default_value=(oldStrength,)*3+(1,);gain.inputs[2].default_value=(oldStrength,)*3+(1,);L.new(gate.outputs[0],gain.inputs[0]);L.new(gain.outputs[0],bg.inputs['Strength'])
def materials(mode,k):
 for i,m in enumerate(newm if mode else oldm):mesh.materials[i]=m
 gain.inputs[1].default_value=(oldStrength*k,)*3+(1,)
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'close-day-render-public.json').write_text(json.dumps(rep,indent=2))
for name,lens in [('door-6m',35),('mapped-footway',31)]:
 q=cams[name];look(q['xyz'],q['target'],900,600,lens)
 for tag,mode,boost in [('oldmat',False,1.),('sourcemat',True,1.),('sourcemat-gain150',True,1.5)]:materials(mode,boost);render(name+'-'+tag)
# Independent daytime skyline color reserve with candidate diffuse sky gain (all context preserved).
D=J/'signal-native-day-1706';q=next(r for r in json.load(open(D/'day-current-depth-private.json'))['rows']if r['name']=='day-north-color');W,H=q['W'],q['H'];z=900/max(W,H);s.render.resolution_x=round(W*z);s.render.resolution_y=round(H*z);cam.location=Vector(q['centerBlender']);cam.rotation_euler=Matrix((Vector(q['rightBlender']),-Vector(q['downBlender']),-Vector(q['forwardBlender']))).transposed().to_euler();cam.data.lens=36*q['fx']/W;cam.data.shift_x=(W/2-q['cx'])/W;cam.data.shift_y=(q['cy']-H/2)/W;materials(True,1.);render('day-north-reserve-sourcemat');materials(True,1.5);render('day-north-reserve-sourcemat-gain150')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-day-close-sourcemat-and-gain-candidate-1717.blend'))
