"""Synchronize exact new lower podium physical geometry to day/night, preserving unique modes."""
import bpy,sys,numpy as np,json,hashlib,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-connected-podium-modes-1851';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ['day','night']
src=J/'signal-guangming-connected-podium-1845/signal-dusk-connected-podium-1845.blend';s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];name='1845 connected measured-inset Guangming podium'
for nm,fc in [('1651 Bright source-consistent physical crown',138),('1772 Guangming physical visible podium relief',3503),('1791 connected crown and podium cap',12)]:
 old=bpy.data.objects[nm];assert len(old.data.polygons)==fc,(nm,len(old.data.polygons));old.hide_render=True;old.hide_set(True)
with bpy.data.libraries.load(str(src),link=False)as(f,t):
 assert name in f.objects;t.objects=[name]
ob=t.objects[0];s.collection.objects.link(ob);ob.hide_render=False;ob.hide_set(False);bpy.context.view_layer.update()
V=np.asarray([tuple(ob.matrix_world@q.co)for q in ob.data.vertices],dtype='<f4');F=np.asarray([j for p in ob.data.polygons for j in p.vertices],dtype='<i4')
def w(v):return Vector((v[0],-v[2],v[1]))
def eye(xz,heading,up=.65):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok
 p=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);q=p+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(p);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();return p.tolist()
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=40;s.cycles.adaptive_threshold=.09;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
report={'mode':mode,'limits':'Exact physical connected lower podium appended from dusk. No source photo emission, no other scene geometry changes, no independent day/night exact pose photograph of this building.','geometrySHA256':hashlib.sha256(V.tobytes()+F.tobytes()).hexdigest(),'vertices':len(V),'faces':len(ob.data.polygons),'eyeXYZ':eye([242.58,581.85],[-1,.32])}
s.render.filepath=str(O/f'{mode}-eye.png');t=time.time();bpy.ops.render.render(write_still=True);report['seconds']=time.time()-t
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-connected-podium-1851.blend'));(O/f'{mode}-sync-public.json').write_text(json.dumps(report,indent=2))
