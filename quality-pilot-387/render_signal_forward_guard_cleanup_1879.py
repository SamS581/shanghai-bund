"""Remove only old duplicate rail/steel faces in measured replacement extent, retaining pale stone retaining walls.
Actual source crop and translated eye validation. Candidate remains experimental until compared."""
import bpy,numpy as np,json,time,bmesh
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-guard-cleanup-1879';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera
p=json.load(open(J/'signal-forward-guard-audit-1877/existing-guard-audit-public.json'));sel={q['face']for q in p['faces']if q['mat'] in (1,2) and q['alongRange'][0]>=-1.7 and q['alongRange'][1]<=p['lengthM']+4 and q['offsetRange'][0]>=-1.4 and q['offsetRange'][1]<=1.4}
old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];assert len(old.data.polygons)==10902;assert 200<len(sel)<650,len(sel)
bm=bmesh.new();bm.from_mesh(old.data);bm.faces.ensure_lookup_table();fs=[bm.faces[i]for i in sel];assert all(f.material_index in (1,2)for f in fs);bmesh.ops.delete(bm,geom=fs,context='FACES_ONLY');bm.to_mesh(old.data);bm.free();old.data.update()
def w(p):return Vector((p[0],-p[2],p[1]))
cam=json.load(open(J/'signal-forward-source-1868/forward-cameras-public.json'));q=next(q for q in cam['views']if q['row']==76);W,H=q['W'],q['H'];c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*q['F']/W;c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler()
s.cycles.samples=18;s.cycles.adaptive_threshold=.15;s.cycles.use_denoising=False;s.render.resolution_percentage=100;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=0;s.render.border_max_y=(H-400)/H
rep={'limits':'Old duplicate steel and cable rail only removed where new measured-lamp alignment overlaps; wall left intact. No inferred ability to walk beyond audited route.','removedFaces':len(sel),'remainingFaces':len(old.data.polygons),'views':[]}
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t})
render('76-cleanup')
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,k,n,i=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;g=float((deck.matrix_world@k).z);C=np.array([xz[0],g+1.65,xz[1]]);target=C+np.array([.57*25,.65,.82*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;s.cycles.samples=28;render('eye-cleanup')
(O/'guard-cleanup-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-forward-guard-cleanup-1879.blend'))
