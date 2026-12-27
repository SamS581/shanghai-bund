"""Append the exact verified fixed tower and decorative roof meshes to selected CP937
day/dusk/night scenes. Keep previous water shading until a broader trial qualifies.
Lighting modes use different appearance, same geometry/matrices. No day/night photo
claim for the Nov2026 construction state."""
import bpy,json,numpy as np,hashlib,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';I=J/'signal-north-integrated-1953';O=J/'signal-north-tower-shared-1954';O.mkdir(exist_ok=True);A=J/'signal-reintegrated-context-1941';W=J/'signal-north-water-1951'
mode=sys.argv[-1];assert mode in ['day','dusk','night']
expect=json.load(open(I/'tower-shared-geometry-hashes-public.json'));names=[e['name'] for e in expect]
src=str(I/'signal-dusk-north-integrated-1953.blend');s=bpy.context.scene;c=s.camera
assert not any(bpy.data.objects.get(n) for n in names)
with bpy.data.libraries.load(src,link=False) as (a,b):
 b.objects=[n for n in names if n in a.objects]
assert len(b.objects)==len(names)
coll=bpy.data.collections.new('1954 north construction source-bounded visual context');s.collection.children.link(coll)
for o in b.objects:coll.objects.link(o)
bpy.context.view_layer.update()
def record(a):
 m=a.data;v=np.asarray([tuple(x.co) for x in m.vertices],dtype='<f4');idx=np.asarray([i for p in m.polygons for i in p.vertices],dtype='<i4');length=np.asarray([len(p.vertices) for p in m.polygons],dtype='<i4');mat=np.asarray([p.material_index for p in m.polygons],dtype='<i4')
 return {'name':a.name,'geometrySHA256':hashlib.sha256(v.tobytes()+idx.tobytes()+length.tobytes()+mat.tobytes()).hexdigest(),'matrixSHA256':hashlib.sha256(np.asarray(a.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(m.polygons)}
got=sorted([record(o) for o in b.objects],key=lambda a:a['name']);assert got==expect,'Tower geometry/matrix mismatch'
# Same fixed 3D texture/shape, appearance mode-specific. Dusk measured texture
# carries source light; day/night skin inferred from recorded material and scene illumination.
if mode!='dusk':
 for nm in ['1952 dusk fixed visible tower front','1952 dusk fixed visible tower side']:
  m=bpy.data.materials[nm];n=m.node_tree.nodes;mix=next(q for q in n if q.type=='MIX_SHADER');mix.inputs[0].default_value=.18 if mode=='day' else .009
  b0=n.get('Principled BSDF');b0.inputs['Roughness'].default_value=.68;b0.inputs['Metallic'].default_value=.02
  # No decorative night LEDs added to an unverified construction-stage tower.
  m.name=f'1954 {mode} estimated construction surface '+nm.split()[-1]
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24 if mode!='night' else 32;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def w(p):return Vector((p[0],-p[2],p[1]))
rep={'mode':mode,'limits':'Exact selected fixed volumetric tower + visual decorative roof geometry shared across all modes; existing CP937 water and walkway retained. Dusk appearance trained; day/night inferred diffuse/low ambient response, not validated same-date photo for construction stage.','instances':got,'views':[]}
def render(name):
 s.render.filepath=str(O/(mode+'-'+name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t});(O/(mode+'-tower-shared-public.json')).write_text(json.dumps(rep,indent=2))
if mode=='dusk':
 for q in [json.load(open(A/'north-context-reserve57-public.json')),next(q for q in json.load(open(W/'water-extra-cameras-public.json')) if q['row']==45)]:
  c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=q['W'];s.render.resolution_y=q['H'];c.data.lens=36*q['F']/q['W'];render('source'+str(q['row']))
# Visually matched standing eye across modes, walk geometry comes from exact CP937.
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];xz=np.array([192.,504.]);iv=ob.matrix_world.inverted();ok,p,no,ix=ob.ray_cast(iv@w([xz[0],10,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30);assert ok;C=np.array([xz[0],float((ob.matrix_world@p).z)+1.65,xz[1]])
f=np.array([.17,.025,-.985]);c.location=w(C);c.rotation_euler=(w(C+25*f)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=900;s.render.resolution_y=562;c.data.lens=36*620/1050;render('eye-north')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-north-tower-shared-1954.blend'))
