"""Ground the inferred adjacent actual canopy to the nearest tested
non-carriageway planted-side terrain. Explicit inferred trunk/branch shape
rather than a levitating foliage volume. Source fit only constrains crown."""
import bpy,numpy as np,json,time,math,bmesh
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];H=np.load(O/'adjacent-roadside-crown-hull-private.npz');p=H['points'];s=bpy.context.scene;cam=s.camera;deps=bpy.context.evaluated_depsgraph_get()
def w(a):return Vector((a[0],-a[2],a[1]))
root=np.array([210.5,-5.6,575.5]);aud=[]
for dx,dz in [(0,0),(.36,0),(-.36,0),(0,.36),(0,-.36)]:
 hit,l,n,ix,o,ma=s.ray_cast(deps,w(root+np.array([dx,3,dz])),Vector((0,0,-1)),distance=8);assert hit and n.z>.7
 ob=o.evaluated_get(deps);m=ob.data.materials[ob.data.polygons[ix].material_index].name;assert 'lower stone and city land'in m,(o.name,m)
 aud.append({'offsetM':[dx,dz],'object':o.name,'material':m,'groundM':float(l.z)})
root[1]=aud[0]['groundM']-.015
# Use existing scene bark palette, physical tapered irregular branching.
mat=bpy.data.materials['1820 pale mottled mature tree bark'];tw=bpy.data.materials['1820 fine dark olive brown twigs'];rng=np.random.default_rng(19842);V=[];F=[];MI=[];up=np.array([0.,1.,0.])
def tube(a,b,r1,r2,mi=0):
 d=b-a;length=np.linalg.norm(d)
 if length<.04:return
 d/=length;u=np.cross(d,up)
 if np.linalg.norm(u)<.07:u=np.cross(d,[1.,0.,0.])
 u/=np.linalg.norm(u);v=np.cross(d,u);n=13;o=len(V)
 for pp,rr in [(a,r1),(b,r2)]:
  for k,t in enumerate(np.linspace(0,2*np.pi,n,endpoint=False)):
   u1=rr*(1+.07*np.cos(3*t+.4)+.04*np.sin(5*t));V.append(w(pp+u1*(np.cos(t)*u+np.sin(t)*v)))
 for i in range(n):F.append((o+i,o+(i+1)%n,o+(i+1)%n+n,o+i+n));MI.append(mi)
# Native source shows mature foliage, not detailed individual trunks.
# Trunk narrows upward and leans toward the supported canopy, while
# lower several metres remain rooted outside the actual carriageway.
nodes=[root,root+np.array([0.,1.3,.02]),root+np.array([-.10,3.4,.13]),root+np.array([-.32,5.8,.34]),root+np.array([-.92,8.1,.55]),np.array([208.3,5.1,576.2]),np.array([207.5,7.2,576.0])]
r=[.21,.177,.143,.122,.101,.066,.035]
for a,b,x,y in zip(nodes[:-1],nodes[1:],r[:-1],r[1:]):tube(a,b,x,y)
obs=p[p[:,1]>1.8];cent=obs[rng.choice(len(obs),12,replace=False)]
for j,z in enumerate(cent):
 a=nodes[3+j%3];mid=(a+z)*.5+up*.22;tube(a,mid,.056 if j<6 else .038,.024);tube(mid,z,.024,.009,1)
 for k in range(2):
  v=z+rng.uniform(-.32,.32,3);v[1]+=.2;tube(z,v,.009,.003,1)
me=bpy.data.meshes.new('1984 adjacent physically grounded tapered trunk');me.from_pydata(V,[],F);me.update();bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(me);bm.free();me.materials.append(mat);me.materials.append(tw);ob=bpy.data.objects.new('1984 adjacent inferred planted trunk and connected limbs',me);s.collection.objects.link(ob)
for i,q in enumerate(me.polygons):q.material_index=MI[i];q.use_smooth=True
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
views=[]
for i in [64,66]:
 cam.location=w(C[i]);co=(p-C[i])@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;x,y=np.maximum(np.floor(uv.min(0)-18).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+18).astype(int),[900,600]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600;bpy.context.view_layer.update();s.render.filepath=str(O/f'adjacent-roadside-crown-rooted-reserve{i}-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'wholePhotoReserve':i,'crop':list(map(int,[x,y,X,Y])),'seconds':time.time()-t})
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31
i=65;start=w(C[i]);dr=Vector((0,0,-1));z=None
for k in range(25):
 hit,h,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
 if not hit:break
 if n.z>.7 and h.z<C[i,1]-.25 and 'guard'not in o.name.lower():z=float(h.z);break
 start=h+dr*.01
assert z is not None
cam.location=w(C[i]);cam.location.z=z+1.65;direction=w(A[2]);direction.z=-.035;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();s.render.filepath=str(O/'adjacent-roadside-crown-rooted-eye65-private.png');bpy.ops.render.render(write_still=True)
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/'adjacent-roadside-crown-rooted-public.json').write_text(json.dumps({'limits':'Inferred grounded trunk beside actual road, root is model ground-supported outside carriageway; source hull constrains canopy shape, not individual branches.','groundFootprintRays':aud,'trunkBranchFaces':len(F),'views':views},indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-adjacent-roadside-crown-rooted-1984-trial.blend'))
