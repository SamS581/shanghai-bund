"""Synchronize the selected physically shaded granite material on exact shared meshes."""
import bpy, json, numpy as np, hashlib,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493'
O=J/'signal-granite-modes-1815';O.mkdir(exist_ok=True)
mode=sys.argv[-1];assert mode in ['day','night']
src=J/'signal-granite-slab-render-1811/signal-dusk-granite-slabs-1811.blend'
ob=bpy.data.objects['1792 connected graded photographic-pattern stone deck']
def hashgeo():
 v=np.asarray([tuple(ob.matrix_world@q.co)for q in ob.data.vertices],dtype='<f4');f=np.asarray([j for p in ob.data.polygons for j in p.vertices],dtype='<i4');return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
bpy.context.view_layer.update()
before=hashgeo()
assert before=='2d9a422449f6d1973f19fe4778a4d075073850978b0659af0923e140230eeb5b',before
s=bpy.context.scene;c=s.camera
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
def eye(xz,heading,up=.8):
 inv=ob.matrix_world.inverted();ok,p,n,ix=ob.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok
 p=np.array([xz[0],float((ob.matrix_world@p).z)+1.65,xz[1]]);q=p+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(p);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler()
 return p.tolist()
def render(name):
 s.render.filepath=str(O/(mode+'-'+name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);return time.time()-t
p=eye([242.58,581.85],[-1,.32]);t1=render('baseline')
V=np.array([tuple(ob.matrix_world@v.co)for v in ob.data.vertices])[:,[0,2,1]];V[:,2]*=-1;V=V.reshape(123,25,3);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(V[:,0,[0,2]],axis=0),axis=1))];width=np.linalg.norm(V[:,-1,[0,2]]-V[:,0,[0,2]],axis=1)
layer=ob.data.uv_layers.new(name='1811 slab metric coordinates');vals=[]
for loop in ob.data.loops:
 i,j=divmod(loop.vertex_index,25);vals.extend([st[i],width[i]*j/24])
layer.data.foreach_set('uv',np.asarray(vals,np.float32))
with bpy.data.libraries.load(str(src),link=False)as(f,t):
 assert '1811 native granite slab material' in f.materials
 t.materials=['1811 native granite slab material']
m=t.materials[0];old=ob.data.materials[0];old.use_fake_user=True;ob.data.materials[0]=m
after=hashgeo();assert after==before
t2=render('candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-granite-1815.blend'))
(O/f'{mode}-sync-public.json').write_text(json.dumps({'mode':mode,'physicalReflectanceMaterial':m.name,'geometrySHA256':after,'eyeCameraXYZ':p,'baselineSeconds':t1,'candidateSeconds':t2,'limits':'Same material, exact geometric deck hash, walking-height actual mode views; no independent day/night whole-photo color validation for this position. Dusk source patterns normalized to approximate reflectance.'},indent=2))
