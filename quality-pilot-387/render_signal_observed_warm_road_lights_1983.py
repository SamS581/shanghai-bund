"""Three independent source-supported roadside luminous head positions,
physical scenic lamp posts and bounded plausible warm illumination. Test
actual whole-photo reserves and walking-height views. Intensity and
unseen stem form inferred; no operational or engineering simulation."""
import bpy,numpy as np,json,sys,time,math,bmesh
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
mode=sys.argv[-1];assert mode in ('day','dusk','night')
D=json.load(open(O/'road-warm-light-fit-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera
def w(v):return Vector((v[0],-v[2],v[1]))
# If needed, append exact earlier selected observed white-head scene fixture.
if mode!='dusk' and '1982 observed shallow dark pole foot plate' not in s.objects:
 with bpy.data.libraries.load(str(O/'signal-dusk-observed-wall-fixture-selected-1982.blend'),link=False)as(a,b):b.objects=[n for n in a.objects if n.startswith('1982 ')]
 for o in b.objects:
  s.collection.objects.link(o)
  if o.type=='LIGHT':o.data.energy=0 if mode=='day' else 13.
 for m in bpy.data.materials:
  if m.name.startswith('1982 observed pole seen pale green'):
   m.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=.05 if mode=='day' else 4.5
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
up=np.array([0.,1.,0.]);new=[];old=[];supports=[];occlusion=[]
def mat(name,color,rough=.55,metal=0.,strength=0.):
 m=bpy.data.materials.new('1983 scenic roadside '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;b.inputs['Emission Color'].default_value=(*color,1);b.inputs['Emission Strength'].default_value=strength;return m
steel=mat('dark graphite post',(.065,.075,.074),.49,.48);shell=mat('dark lamp housing',(.12,.11,.09),.5,.37);clear=mat('warm visible small diffuser',(1.,.61,.25),.37,.0,0 if mode=='day' else (6.5 if mode=='dusk' else 14.))
def mesh(n,V,F,m,smooth=False):
 q=bpy.data.meshes.new('1983 '+n);q.from_pydata([w(p)for p in V],[],F);q.update();bm=bmesh.new();bm.from_mesh(q);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(q);bm.free();q.update();o=bpy.data.objects.new('1983 '+n,q);s.collection.objects.link(o);q.materials.append(m);new.append(o)
 if smooth:
  for p in q.polygons:p.use_smooth=len(p.vertices)==4
 return o
def tube(n,a,b,r1,r2,m):
 d=b-a;d/=np.linalg.norm(d);u=np.cross(d,np.array([1.,0.,0.]))
 if np.linalg.norm(u)<.1:u=np.cross(d,np.array([0.,0.,1.]))
 u/=np.linalg.norm(u);v=np.cross(d,u);k=12;angles=np.linspace(0,2*np.pi,k,endpoint=False);V=[p+r*(np.cos(t)*u+np.sin(t)*v)for p,r in [(a,r1),(b,r2)]for t in angles];F=[(j,(j+1)%k,(j+1)%k+k,j+k)for j in range(k)]+[tuple(range(k-1,-1,-1)),tuple(range(k,2*k))];return mesh(n,V,F,m,True)
def oval(n,p,U,N,rx,ry,rz,m):
 V=[];F=[];k=20;rows=9
 for t in np.linspace(-np.pi/2,np.pi/2,rows):
  for a in np.linspace(0,2*np.pi,k,endpoint=False):
   V.append(p+U*rx*np.cos(t)*np.cos(a)+N*rz*np.cos(t)*np.sin(a)+up*ry*np.sin(t))
 for j in range(rows-1):
  for i in range(k):F.append((j*k+i,j*k+(i+1)%k,(j+1)*k+(i+1)%k,(j+1)*k+i))
 return mesh(n,V,F,m,True)
for key,data in D.items():
 head=np.array(data['position']);start=w(head+up);dr=Vector((0,0,-1));ground=None;name=None
 for _ in range(40):
  h,l,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=18)
  if not h:break
  if n.z>.7 and any(term in o.name.lower()for term in ['terrain','street','road','paving','ground','floor'])and head[1]-l.z>3:
   ground=float(l.z);name=o.name;break
  start=l+dr*.012
 assert ground is not None
 # Estimate unobtrusive post 0.30m towards planting side from visible head.
 # Pole height is physically grounded, source constrains light not hidden foot.
 dir0=np.array([1.,0.,.13]);dir0/=np.linalg.norm(dir0);across=np.cross(dir0,up);across/=np.linalg.norm(across)
 foot=head+dir0*.25;foot[1]=ground;tip=foot.copy();tip[1]=head[1]+.03
 tube(key+' slender tapered pole',foot,tip,.105,.042,steel)
 tube(key+' low substantial base',foot,foot+up*.32,.145,.105,steel)
 tube(key+' short top mounting arm',tip,head+up*.035,.043,.037,steel)
 oval(key+' actual source-centered dark lamp shell',head+up*.06,dir0,across,.26,.10,.13,shell)
 oval(key+' small luminous lower surface',head-up*.012,dir0,across,.21,.043,.095,clear)
 # Existing inferred pool nearest to measured center is moved only if
 # semantically identified and within ten m; do not double count.
 nearby=[o for o in s.objects if o.type=='LIGHT' and o.name.startswith('1661 warm city street pool') and (o.matrix_world.translation-w(head)).length<10 and o not in old]
 if nearby:
  near=min(nearby,key=lambda o:(o.matrix_world.translation-w(head)).length);old.append(near)
 light=bpy.data.lights.new('1983 '+key+' inferred physical warm pool','SPOT');light.energy=0 if mode=='day' else (74 if mode=='dusk' else 220);light.color=(1.,.66,.32);light.spot_size=math.radians(118);light.spot_blend=.72;light.shadow_soft_size=.14
 o=bpy.data.objects.new(light.name,light);s.collection.objects.link(o);o.location=w(head-up*.105);o.rotation_euler=Vector((0,0,-1)).to_track_quat('-Z','Y').to_euler();new.append(o)
 supports.append({'light':key,'poleHeightM':float(tip[1]-ground),'groundObject':name,'inferredWatts':light.energy,'replacedInferredPool':near.name if nearby else None})
# Local visible leaf gap around the right source head, not a general canopy
# deletion. This is explicitly inferred local foliage motion/visibility.
head=w(np.array(D['right_road_warm']['position']))
for ob in list(s.objects):
 if ob.type!='MESH' or not ob.name.startswith('1683 observed mature roadside canopy hull foliage'):continue
 oldMesh=ob.data;me=oldMesh.copy();bm=bmesh.new();bm.from_mesh(me);kill=[]
 for f in bm.faces:
  p=ob.matrix_world@f.calc_center_median()
  if (p-head).length<.38:kill.append(f)
 if kill:
  count=len(kill);bmesh.ops.delete(bm,geom=kill,context='FACES_ONLY');bm.to_mesh(me);me.update();occlusion.append((ob,oldMesh,me,count))
 bm.free()
print('WARM LAMP SUPPORT',supports,'local leaf faces',[(o.name,k)for o,_,_,k in occlusion],flush=True)
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
def toggle(on):
 for o in new:o.hide_render=not on
 for o in old:o.hide_render=on
 for o,oldme,ne,k in occlusion:o.data=ne if on else oldme
 bpy.context.view_layer.update()
views=[]
if mode=='dusk':
 s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
 pts=np.array([d['position']for d in D.values()])
 for i in [64,66]:
  cam.location=w(C[i]);co=(pts-C[i])@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;x,y=np.maximum(np.floor(uv.min(0)-45).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+65).astype(int),[900,600]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
  for on in [False,True]:
   toggle(on);s.render.filepath=str(O/f'road-warm-{mode}-reserve{i}-{"candidate" if on else "prior"}-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'wholePhotoReserve':i,'crop':list(map(int,[x,y,X,Y])),'variant':'candidate'if on else'prior','seconds':time.time()-t})
# Actual eye-height walk looking along actual shore heading; no camera teleport.
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
for i in ([65]if mode=='dusk' else [65,67]):
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(30):
  hit,p,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not hit:break
  if n.z>.7 and p.z<C[i,1]-.25 and 'guard'not in o.name.lower():z=float(p.z);break
  start=p+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65
 direction=w(A[2]);direction.z=-.035;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
 for on in ([True] if mode=='dusk' else [False,True]):
  toggle(on);s.render.filepath=str(O/f'road-warm-{mode}-eye{i}-{"candidate" if on else "prior"}-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'walkingStation':i,'variant':'candidate'if on else'prior','eyeHeightM':1.65,'seconds':time.time()-t})
toggle(True);cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/f'road-warm-{mode}-render-public.json').write_text(json.dumps({'limits':'Triangulated actual lamp luminous centers; hidden pole and illumination power inferred; scene rendering only.','mode':mode,'supports':supports,'localizedRemovedLeafFaces':sum(k for o,a,b,k in occlusion),'views':views},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-observed-warm-lamps-1983-trial.blend'))
