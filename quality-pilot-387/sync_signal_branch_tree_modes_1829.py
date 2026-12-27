"""Synchronize exact selected CP904 trees into prior physically shaded day/night scenes."""
import bpy,numpy as np,json,hashlib,sys,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-branch-modes-1829';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ['day','night']
src=J/'signal-tree-branch-render-1820/signal-dusk-branch-clusters-1820.blend'
s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];names=[f'1820 connected tree {q} branches'for q in 'AB']+[f'1820 irregular tree {q} lobed leaf sprays'for q in 'AB']
for name in 'AB':
 for suff in ['branching','supported leaves']:
  ob=bpy.data.objects[f'1763 south rooted tree {name} {suff}'];ob.hide_render=True;ob.hide_set(True)
with bpy.data.libraries.load(str(src),link=False)as(f,t):
 assert all(n in f.objects for n in names);t.objects=names
for o in t.objects:s.collection.objects.link(o);o.hide_render=False;o.hide_set(False)
bpy.context.view_layer.update()
def meshhash(o):
 v=np.asarray([tuple(o.matrix_world@q.co)for q in o.data.vertices],dtype='<f4');f=np.asarray([j for p in o.data.polygons for j in p.vertices],dtype='<i4');return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
rec={'mode':mode,'limits':'Exact same source branch/leaf meshes appended, physical world materials used across modes. Static geometry and navigation not altered other than local canopy. No independent day/night tree color validation.','hashes':{o.name:meshhash(o)for o in t.objects}}
def w(v):return Vector((v[0],-v[2],v[1]))
def eye(xz,heading,up=.8):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok
 loc=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);q=loc+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(loc);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();return loc.tolist()
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=36;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
rec['eyeCameraXYZ']=eye([242.58,581.85],[-1,.32]);s.render.filepath=str(O/f'{mode}-eye.png')
if mode=='day':
 t=time.time();bpy.ops.render.render(write_still=True);rec['renderSeconds']=time.time()-t
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-branch-linked-1829.blend'))
(O/f'{mode}-sync-public.json').write_text(json.dumps(rec,indent=2))
