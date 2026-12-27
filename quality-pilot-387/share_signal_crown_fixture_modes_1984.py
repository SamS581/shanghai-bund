"""Copy the exact selected dusk real-observed pole and new branch/leaf
meshes into the other lighting modes, using physically shaded materials.
No original foreground daylight/night survey is available for direct
comparison: verify world geometry, support and eye-height appearance."""
import bpy,numpy as np,json,sys,time,hashlib
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night')
src=O/'signal-dusk-roadside-crown-selected-1983.blend';s=bpy.context.scene;cam=s.camera;Q=np.load(O/'local-canopy-calibrated-private.npz');C,A=Q['C'],Q['frame']
def w(v):return Vector((v[0],-v[2],v[1]))
with bpy.data.libraries.load(str(src),link=False) as (a,b):
 b.objects=[n for n in a.objects if n.startswith('1982 ')or n.startswith('1983 new ')]
new=b.objects
for o in new:
 s.collection.objects.link(o)
 if o.type=='LIGHT':o.data.energy=0 if mode=='day' else 15.
for m in bpy.data.materials:
 if m.name.startswith('1982 observed pole seen pale green'):
  m.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=.02 if mode=='day' else 4.2
assert len(new)==19
def h(o):
 a=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',a);a=a.reshape(-1,3);M=np.array(o.matrix_world);v=np.ascontiguousarray(a@M[:3,:3].T+M[:3,3],dtype='<f4')
 f=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',f)
 return hashlib.sha256(v.tobytes()+f.astype('<i4').tobytes()).hexdigest()
hashes={o.name:h(o)for o in new if o.type=='MESH'}
bpy.context.view_layer.update();D=json.load(open(O/'wall-fixture-geometry-private.json'));W=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));base=np.array(D['worldPoints'][0]);u=D['baseWallU'];base[1]=W['leftTop']+(W['rightTop']-W['leftTop'])*(u-W['leftU'])/(W['rightU']-W['leftU'])+.012;U=np.array(W['horizontalAxis'])
v=base+U*.18+np.array([0,.18,0]);deps=bpy.context.evaluated_depsgraph_get();hit,loc,no,ix,o,ma=s.ray_cast(deps,w(v),Vector((0,0,-1)),distance=.6);assert hit and o.name.startswith('1982 ')and loc.z>base[1]-.2
support=o.name
leaf=s.objects['1983 new source bounded curved leaf volume'];assert len(leaf.data.polygons)==390960
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
views=[]
for i in [65,67]:
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(25):
  h0,p0,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not h0:break
  if n.z>.7 and p0.z<C[i,1]-.25 and 'guard' not in o.name.lower():z=float(p0.z);break
  start=p0+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65;direction=w(A[2]);direction.z=-.035;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
 for on in ([False,True]if i==65 else[True]):
  for o in new:o.hide_render=not on
  bpy.context.view_layer.update();s.render.filepath=str(O/f'roadside-shared-{mode}-eye{i}-{"candidate"if on else"prior"}-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'walkingStation':i,'variant':'candidate'if on else'prior','eyeHeightM':1.65,'seconds':time.time()-t})
for o in new:o.hide_render=False
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/f'roadside-shared-{mode}-public.json').write_text(json.dumps({'limits':'Exact shared selected CP968 geometry; white head emission and glow inferred. Physical leaf translucency and pigment shared. No direct day/night near-view ground truth.','mode':mode,'totalSharedObjects':len(new),'meshHashes':hashes,'fixtureSupport':support,'leafTriangles':len(leaf.data.polygons),'views':views},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-roadside-shared-crown-fixture-1984-trial.blend'))
