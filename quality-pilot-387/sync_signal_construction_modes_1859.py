"""Apply selected surveyed-source construction geometry and packed physical cloth to both lighting modes.
Leave all other geometry, mode-specific materials and lights untouched; exact matching world mesh & UV verification."""
import bpy,sys,numpy as np,json,hashlib,time,bmesh
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-construction-modes-1859';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ['day','night']
src=J/'signal-adjacent-construction-refined-1857/signal-dusk-cloth-refined-1857.blend';s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];name='1855 connected cloth and upper masonry'
old=bpy.data.objects['1665 physical coherent near-context facade bodies'];assert len(old.data.polygons)==23302
bm=bmesh.new();bm.from_mesh(old.data);bm.faces.ensure_lookup_table();sel=[f for f in bm.faces if f.material_index in (7,8,9,10) and all(130<v.co.x<180 and -620<v.co.y<-570 for v in f.verts)];assert len(sel)==1616,len(sel)
bmesh.ops.delete(bm,geom=sel,context='FACES_ONLY');bm.to_mesh(old.data);bm.free();old.data.update()
with bpy.data.libraries.load(str(src),link=False)as(f,t):
 assert name in f.objects;t.objects=[name]
ob=t.objects[0];s.collection.objects.link(ob);ob.hide_render=False;ob.hide_set(False);bpy.context.view_layer.update()
def hashGeom(o):
 V=np.asarray([tuple(o.matrix_world@q.co)for q in o.data.vertices],dtype='<f4');F=np.asarray([j for p in o.data.polygons for j in p.vertices],dtype='<i4')
 H=hashlib.sha256(V.tobytes()+F.tobytes());return H.hexdigest()
uv=np.asarray([tuple(q.uv)for q in ob.data.uv_layers['clothFixed'].data],dtype='<f4');uvHash=hashlib.sha256(uv.tobytes()).hexdigest()
texture=next(i for i in bpy.data.images if 'front-cloth-reflectance-private' in i.name);assert texture.packed_file is not None
textureHash=hashlib.sha256(texture.packed_file.data).hexdigest()
def w(v):return Vector((v[0],-v[2],v[1]))
def eye(xz):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok
 q=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);target=np.array([166,q[1]+4,585]);c.location=w(q);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();return q.tolist()
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=40;s.cycles.adaptive_threshold=.09;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
report={'mode':mode,'limits':'Same fixed construction geometry and source-relative fabric reflectance, no photographic emission. Day/night eye views not exactly source-matched. Other native mode materials preserved.','newGeometrySHA256':hashGeom(ob),'remainingContextGeometrySHA256':hashGeom(old),'clothUVSHA256':uvHash,'clothPackedSHA256':textureHash,'newFaceCount':len(ob.data.polygons),'removedFaces':1616,'eyeXYZ':eye([242.58,581.85])}
import os
if os.environ.get('BUND_SYNC_AND_GROUND')=='1':
 (O/f'{mode}-sync-public.json').write_text(json.dumps(report,indent=2))
 script=Path.cwd()/'quality-pilot-387/fix_signal_visitor_grounding_1862.py'
 exec(compile(script.read_text(),str(script),'exec'),{'__name__':'__main__'})
else:
 s.render.filepath=str(O/f'{mode}-eye.png');t=time.time();bpy.ops.render.render(write_still=True);report['seconds']=time.time()-t
 bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-construction-1859.blend'));(O/f'{mode}-sync-public.json').write_text(json.dumps(report,indent=2))
