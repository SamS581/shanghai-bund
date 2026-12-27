"""Copy exact selected rooted adjacent canopy and actual source-centered
scenic lamps to each lighting mode. Source centers and geometry remain
common; inferred physical emission differs by mode."""
import bpy,numpy as np,json,sys,time,hashlib
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','dusk','night')
s=bpy.context.scene;cam=s.camera;Q=np.load(O/'local-canopy-calibrated-private.npz');C,A=Q['C'],Q['frame'];new=[]
def w(p):return Vector((p[0],-p[2],p[1]))
def append(p,condition):
 with bpy.data.libraries.load(str(p),link=False) as (a,b):b.objects=[n for n in a.objects if condition(n)]
 for o in b.objects:
  s.collection.objects.link(o);new.append(o)
def crown(n):return n.startswith(('1984 adjacent new ','1984 fill new ','1984 adjacent inferred planted trunk'))
def lamp(n):return n.startswith(('1983 far_left_warm ','1983 mid_canopy_warm ','1983 right_road_warm '))
if mode!='dusk':append(O/'signal-dusk-corrected-hotel-native-selected-1986.blend',crown)
if mode!='night':append(O/'signal-night-observed-warm-lamps-selected-1984.blend',lamp)
for o in new:
 if o.type=='LIGHT'and lamp(o.name):o.data.energy=0 if mode=='day' else 74.
for m in bpy.data.materials:
 if m.name.startswith('1983 scenic roadside warm visible small diffuser'):
  m.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=.0 if mode=='day'else(6.5 if mode=='dusk'else 14.)
# Source measured warm head visibility; exact same mesh geometry in modes.
model=[o for o in s.objects if (crown(o.name)or lamp(o.name))and o.type=='MESH']
def h(o):
 a=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',a);M=np.array(o.matrix_world);v=np.ascontiguousarray(a.reshape(-1,3)@M[:3,:3].T+M[:3,3],dtype='<f4');f=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',f);return hashlib.sha256(v.tobytes()+f.astype('<i4').tobytes()).hexdigest()
hashes={o.name:h(o)for o in model};assert len(hashes)>=20,(len(hashes),[o.name for o in model])
# Actual translated walk views with same structural scene.
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();views=[]
for i in [65,67]:
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(25):
  h,p,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not h:break
  if n.z>.7 and p.z<C[i,1]-.25 and 'guard'not in o.name.lower():z=float(p.z);break
  start=p+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65;d=w(A[2]);d.z=-.035;cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
 for on in ([False,True]if i==65 else[True]):
  for o in new:o.hide_render=not on
  bpy.context.view_layer.update();s.render.filepath=str(O/f'roadside-adjacent-shared-{mode}-eye{i}-{"candidate"if on else"prior"}-private.png');t0=time.time();bpy.ops.render.render(write_still=True);views.append({'walkingStation':i,'variant':'candidate'if on else'prior','seconds':time.time()-t0})
for o in new:o.hide_render=False
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/f'roadside-adjacent-shared-{mode}-public.json').write_text(json.dumps({'limits':'Shared actual source-constrained scenic geometry; near-night/day illumination and inferred rooted tree shape not directly measured.','mode':mode,'sharedGeometryHashes':hashes,'appendedObjects':len(new),'views':views},indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-adjacent-shared-1985-trial.blend'))
