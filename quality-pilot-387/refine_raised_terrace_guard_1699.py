"""Remove only old duplicate guard segments in independently fitted inland bay.
Existing candidate physical rail has correct source line; no stairs fabricated.
"""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-east-bank-rail-extension-candidate';O=J/'signal-raised-terrace-1699';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(v):return np.array([float(v[0]),float(v[2]),-float(v[1])])
r=json.load(open(A/'raised-terrace-rail-and-landing-public.json'));p=np.array(r['farRail']['chosenEndpointsXZ']);d=(p[1]-p[0])/np.linalg.norm(p[1]-p[0]);n=np.array([-d[1],d[0]]);L=np.linalg.norm(p[1]-p[0]);old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];me=old.data;bm=bmesh.new();bm.from_mesh(me)
for orig,normal in [(p[0],d),(p[1],-d),(p[0]-.20*n,n),(p[0]+.85*n,-n)]:
 pp=world([orig[0],0,orig[1]]);nn=Vector((float(normal[0]),-float(normal[1]),0));co=old.matrix_world.inverted()@pp;no=old.matrix_world.to_3x3().transposed()@nn
 bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.00003,plane_co=co,plane_no=no,clear_inner=False,clear_outer=False)
drop=[];counts={}
for f in bm.faces:
 q=local(old.matrix_world@f.calc_center_median());xz=q[[0,2]]-p[0];t=xz@d;lat=xz@n
 if -.0001<t<L+.0001 and -.2001<lat<.8501 and -3.15<q[1]<-.70 and f.material_index in (1,2):
  drop.append(f);counts[str(f.material_index)]=counts.get(str(f.material_index),0)+1
bmesh.ops.delete(bm,geom=drop,context='FACES_ONLY');bm.to_mesh(me);bm.free();me.update()
rep={'oldObject':old.name,'removedByMaterial':counts,'scopeLengthM':float(L),'scopeInlandM':[-.2,.85],'limits':'Local duplicate formerly inferred rail and curb only. No ground/previous source rail or source-inferred new terrain deletion. Candidate stairs and transitions still unresolved.'}
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-terrace-scoped-1699.blend'))
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
for o in s.objects:
 if o.type=='MESH' and not o.hide_render and o.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):o.hide_render=True
s.render.resolution_x=900;s.render.resolution_y=900;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0.;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
rep['actualViews']=[]
for label,c in [('source65',C[65]),('source68',C[68]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-scoped-terrace-preview.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'view':label,'seconds':time.time()-st});(O/'scoped-terrace-public.json').write_text(json.dumps(rep,indent=2))
