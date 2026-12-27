"""Synchronize selected Huarong physical geometry and two tree transforms across day/night.
Preserve existing mode-specific original materials; new native textures are non-emissive physical color.
"""
import bpy,numpy as np,json,hashlib,sys,os,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-historic-mode-sync-1912';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ('day','night')
src=Path(os.environ['BUND_HISTORIC_DUSK']);scene=bpy.context.scene;c=scene.camera
name='1757 Huarong photograph constrained structure';old=bpy.data.objects[name];old_count=len(old.data.polygons);oldmats={m.name:m for m in old.data.materials}
# Appending the selected object under an exact unique name requires renaming the old instance temporarily.
old.name='1912 previous local Huarong body'
with bpy.data.libraries.load(str(src),link=False) as (f,b):
 selected=[x for x in f.objects if x==name or x.startswith('1901 ') or x.startswith('1909 native photo-constrained')]
 b.objects=selected
col=bpy.data.collections.new('1912 selected historic physical context');scene.collection.children.link(col)
newobjs=[]
for ob in b.objects:
 assert ob and ob.type=='MESH';col.objects.link(ob);ob.hide_render=False;ob.hide_set(False);newobjs.append(ob)
 # Original mode-specific materials retain the exact existing shader. Textured source-derived newly named
 # materials stay physically lit; they do not replace any unrelated day/night city lights.
 for k,m in enumerate(ob.data.materials):
  if not m:continue
  key=m.name
  for candidate in oldmats:
   if key==candidate or key.startswith(candidate+'.'):
    ob.data.materials[k]=oldmats[candidate];break
assert bpy.data.objects.get(name)
bpy.data.objects.remove(old,do_unlink=True)
# Exact selected scale transformations from CP923, linked original leaf/branch data retained.
r=json.load(open(J/'signal-historic-occlusion-render-1905/tree-render-public.json'))
for q in r['transforms']:
 ob=bpy.data.objects[q['object']];ob.matrix_world=Matrix(q['selectedMatrix'])
bpy.context.view_layer.update()
def h(ob):
 m=ob.data;v=np.asarray([tuple(x.co)for x in m.vertices],dtype='<f4');f=np.asarray([i for p in m.polygons for i in p.vertices],dtype='<i4');return {'geometrySHA256':hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest(),'transformSHA256':hashlib.sha256(np.asarray(ob.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(m.polygons)}
rep={'mode':mode,'limits':'Exact selected dusk scene geometry reused, old mode-specific original physical shaders preserved. Source-derived new facade colors from dusk are a material approximation, not independently verified day/night appearance; no emissive photo.','previousHuarongFaces':old_count,'objects':{ob.name:h(ob)for ob in newobjs},'treeTransforms':{q['object']:h(bpy.data.objects[q['object']])for q in r['transforms']},'views':[]}
def w(p):return Vector((p[0],-p[2],p[1]))
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@k).z);C=np.array([xz[0],gy+1.65,xz[1]]);c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;c.data.shift_x=c.data.shift_y=0;scene.render.use_border=False;scene.render.use_crop_to_border=False;scene.render.resolution_x=960;scene.render.resolution_y=600;scene.render.resolution_percentage=100;scene.cycles.samples=32;scene.cycles.adaptive_threshold=.12;scene.cycles.use_denoising=False
for lab,target,fx in [('forward',C+np.array([.18*25,3.,.98*25]),690),('south-east',C+np.array([.82*25,.45,.57*25]),620)]:
 c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*fx/1050;scene.render.filepath=str(O/f'{mode}-{lab}.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':lab,'seconds':time.time()-now})
(O/f'{mode}-sync-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-historic-sync-1912.blend'))
