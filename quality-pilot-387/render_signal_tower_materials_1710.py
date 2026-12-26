"""Conservative signal tower corrected east annex and observed close PBR material candidate.
Actual full-context comparisons; no source imagery is fetched or published here."""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-tower-daylight-candidate-1709';O=J/'signal-tower-render-1710';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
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
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=14;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def look(C,T,W,H,lens):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=W;s.render.resolution_y=H
def view(q):
 W,H=q['W'],q['H'];z=900/max(W,H);s.render.resolution_x=round(W*z);s.render.resolution_y=round(H*z);cam.location=Vector(q['centerBlender']);cam.rotation_euler=Matrix((Vector(q['rightBlender']),-Vector(q['downBlender']),-Vector(q['forwardBlender']))).transposed().to_euler();cam.data.lens=36*q['fx']/W;cam.data.shift_x=(W/2-q['cx'])/W;cam.data.shift_y=(q['cy']-H/2)/W
rows={r['id']:r for r in json.load(open(A/'geometry-recovery-private/journey-registered-poses-1505-private.json'))}
q=json.load(open(A/'commons163-165-near-pose-private.json'))['163'];c=np.array(json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))['actualWalkingHeightCameraXYZ'])
rep={'geometry':'Conservative source-constrained east bays; exact original vertex mesh verified, prior material overrides preserved for unchanged and identical triangles. Source 166 close color/height/roughness approximate. No other scene objects modified.','actualViews':[]}
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'tower-render-public.json').write_text(json.dumps(rep,indent=2))
# All views full context; reserve2 exact unmodified camera parameters from 1590.
for label,variant in [('old',False),('candidate',True)]:
 if variant:
  obj.data=mesh
  for i,m in enumerate(newm):mesh.materials[i]=m
  bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-tower-day-candidate-1710.blend'))
 view(q);render('source163-near-'+label)
 look(rows['2248926842645933']['candidateCameraLocalM'],[153,16,500],800,650,36*410/800);render('reserve2-east-'+label)
 look(c,[153,7,500],900,600,35);render('walking-tower-'+label)
