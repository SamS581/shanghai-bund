"""Synchronize selected dusk shore-only visual context to day and night.
Native mode lighting and existing assets remain; exact selected geometry and linked tree transforms reused."""
import bpy,numpy as np,json,time,sys,hashlib,bmesh,os
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-context-modes-1894';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ('day','night')
src=Path(os.environ['BUND_SELECTED_FORWARD_DUSK']);s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
# Same removed old guard faces as CP917, not the original retaining wall.
p=json.load(open(J/'signal-forward-guard-audit-1877/existing-guard-audit-public.json'));sel={q['face']for q in p['faces']if q['mat'] in (1,2) and q['alongRange'][0]>=-1.7 and q['alongRange'][1]<=p['lengthM']+4 and q['offsetRange'][0]>=-1.4 and q['offsetRange'][1]<=1.4}
old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];assert len(old.data.polygons)==10902 and len(sel)==552
bm=bmesh.new();bm.from_mesh(old.data);bm.faces.ensure_lookup_table();fs=[bm.faces[i]for i in sel];assert all(f.material_index in (1,2)for f in fs);bmesh.ops.delete(bm,geom=fs,context='FACES_ONLY');bm.to_mesh(old.data);bm.free();old.data.update()
proto={}
for q in json.load(open(J/'signal-forward-canopy-render-1884/canopy-render-public.json'))['placements']:
 for k in q['objects']:proto[k]=(q['prototype'],'branches' if 'branches' in k else 'leaves')
nr=J/'signal-forward-canopy-near-refined-1892/canopy-refinement-public.json'
if nr.exists():
 for q in json.load(open(nr))['placements']:
  for k in q['objects']:proto[k]=(q['prototype'],'branches' if 'branches' in k else 'leaves')
def geomHash(o):
 v=np.asarray([tuple(q.co)for q in o.data.vertices],dtype='<f4');f=np.asarray([j for p in o.data.polygons for j in p.vertices],dtype='<i4');return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
with bpy.data.libraries.load(str(src),link=False)as(f,target):
 names=[n for n in f.objects if n=='1876 fixed forward waterfront scene' or n.startswith('1884 roadside ') or n.startswith('1890 near roadside ') or n.startswith('1893 ') and n.endswith('depth scenic mass')]
 assert '1876 fixed forward waterfront scene' in names and sum(n.startswith('1884 roadside ')for n in names)==30
 target.objects=names
new=bpy.data.collections.new('1894 synchronized shore scenery');s.collection.children.link(new);hashes={};treeHashes={}
for ob in target.objects:
 if ob.name in proto:
  typ,kind=proto[ob.name];ref=bpy.data.objects[f'1820 connected tree {typ} branches' if kind=='branches' else f'1820 irregular tree {typ} lobed leaf sprays']
  key=typ+kind
  if key not in treeHashes:
   h1=geomHash(ob);h2=geomHash(ref);assert h1==h2,(ob.name,h1,h2);treeHashes[key]=h2
  dup=ob.data;ob.data=ref.data
  if dup.users==0:bpy.data.meshes.remove(dup)
 new.objects.link(ob);ob.hide_render=False;ob.hide_set(False);hashes[ob.name]={'transformSHA256':hashlib.sha256(np.asarray(ob.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(ob.data.polygons),'geometrySHA256':treeHashes[proto[ob.name][0]+proto[ob.name][1]]if ob.name in proto else geomHash(ob)}
# Shade illumination differs by mode, but geometry stays exact. Night gains four inferred physical warm lamp pools.
rail=bpy.data.objects['1876 fixed forward waterfront scene'];assert rail
mat=next(m for m in rail.data.materials if m.name.startswith('1876 warm frosted lantern glass'));bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
bs.inputs['Emission Strength'].default_value=0.0 if mode=='day' else 3.0
if mode=='night':
 L=json.load(open(J/'signal-forward-rail-fit-1874/forward-rail-fit-public.json'))['pointsXYZ']
 for i in range(1,5):
  p=L[f'L{i}_shade'];data=bpy.data.lights.new(f'1894 inferred warm rail lantern {i}',type='POINT');data.energy=130.;data.color=(1.,.77,.40);data.shadow_soft_size=.24;ob=bpy.data.objects.new(data.name,data);new.objects.link(ob);ob.location=(p[0],-p[2],p[1]-.10)
bpy.context.view_layer.update()
def w(q):return Vector((q[0],-q[2],q[1]))
def eye(xz,heading):
 iv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@p).z);C=np.array([xz[0],gy+1.65,xz[1]]);target=C+np.array([heading[0]*25,.65,heading[1]*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();return C.tolist()
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=32;s.cycles.adaptive_threshold=.11;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
rep={'mode':mode,'limits':'Same physical geometry/source texture and linked tree transforms as selected dusk, mode-specific warm lights are visually estimated (not photometry), no new navigation or ferry operation. Source-derived dusk albedo for far context not independently day/night validated.','removedGuardFaces':len(sel),'remainingGuardFaces':len(old.data.polygons),'objects':hashes,'views':[]}
for lab,hd in [('forward',[.57,.82]),('south-east',[.82,.57])]:
 eyeXYZ=eye([240.,582.3],hd);s.render.filepath=str(O/f'{mode}-{lab}.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':lab,'eyeXYZ':eyeXYZ,'seconds':time.time()-now})
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-forward-context-1894.blend'));(O/f'{mode}-sync-public.json').write_text(json.dumps(rep,indent=2))
