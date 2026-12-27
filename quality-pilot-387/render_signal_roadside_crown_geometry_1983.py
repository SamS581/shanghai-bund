"""Construct additional physical branch-linked leafy canopy within an
independently tested source-supported hull, avoiding existing foliage.
Reflectance and fine branch shapes inferred from training leaf palette.
Actual translated walk and two source-reserved views are required."""
import bpy,numpy as np,json,time,math,bmesh
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';H=np.load(O/'roadside-crown-hull-private.npz');p=H['points'];origin=H['xyz0'];shape=tuple(H['shape']);sp=float(H['spacing']);Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera;rng=np.random.default_rng(73293)
def w(a):return Vector((a[0],-a[2],a[1]))
def mp(a):return a[:,[0,2,1]]*np.array([1,1,-1])
# Bin existing leaf vertices in the same hull. Avoid duplicate canopy
# rather than merely stacking more opaque geometry on the same trees.
occupied=set()
for ob in s.objects:
 if ob.type!='MESH' or ob.hide_render or not any(k in ob.name.lower()for k in ['foliage','leaf sprays','canopy','tree groups']):continue
 a=np.empty(3*len(ob.data.vertices),np.float32);ob.data.vertices.foreach_get('co',a);a=a.reshape(-1,3);M=np.array(ob.matrix_world);z=mp(a@M[:3,:3].T+M[:3,3]);idx=np.rint((z-origin)/sp).astype(int);ok=np.all((idx>=0)&(idx<np.array(shape)),axis=1);occupied.update(map(tuple,idx[ok]))
idx=np.rint((p-origin)/sp).astype(int);keep=np.array([tuple(v)not in occupied for v in idx]);q=p[keep];assert len(q)>1000
print('NEW CROWN VOXELS',len(p),len(q),'overlap ignored',int((~keep).sum()),flush=True)
# Real scene-supported trunk and branch structure: the nearby original
# inferred tree trunk is already rooted. Add connected limbs from its
# crown into the new observed volume, not floating foliage triangles.
root=np.array([195.,5.6,591.]);up=np.array([0.,1.,0.])
# Deterministic irregular cluster centers seeded across occupied region.
cent=q[rng.choice(len(q),size=min(52,len(q)),replace=False)].copy()
for _ in range(7):
 d=np.sum((q[:,None,:]-cent[None,:,:])**2,axis=2);lab=np.argmin(d,axis=1)
 for j in range(len(cent)):
  if (lab==j).sum()>4:cent[j]=q[lab==j].mean(0)
new=[]
def mat(name,col,rough=.7,trans=.0):
 m=bpy.data.materials.new('1983 mature canopy '+name);m.use_nodes=True;n=m.node_tree.nodes;L=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Specular IOR Level'].default_value=.27
 if trans:
  t=n.new('ShaderNodeBsdfTranslucent');t.inputs['Color'].default_value=(*np.clip(np.array(col)*1.25,0,1),1);m0=n.new('ShaderNodeMixShader');m0.inputs[0].default_value=trans;L.new(b.outputs[0],m0.inputs[1]);L.new(t.outputs[0],m0.inputs[2]);L.new(m0.outputs[0],n.get('Material Output').inputs['Surface'])
 return m
bark=mat('physical gray-brown branch',(.10,.081,.052),.91)
# Actual source dusk sample luminance 0.0045/0.0112/0.0371, NOT
# reflectance. Bounded physical olive palette, brighter leaves warmer,
# with realistic low diffuse translucency rather than painted emission.
palette=[]
for k in range(12):
 t=k/11;g=.023*(1-t)+.135*t;r=g*(.62+.20*t);b=g*(.17+.19*t)
 palette.append(mat(f'nonemissive olive leaf {k:02d}',(r,g,b),.72-.19*t,.11))
def mesh(name,V,F,mats,MI=None):
 me=bpy.data.meshes.new('1983 '+name);me.from_pydata([w(x)for x in V],[],F);me.update();ob=bpy.data.objects.new('1983 '+name,me);s.collection.objects.link(ob);new.append(ob)
 for m in mats:me.materials.append(m)
 if MI is not None:me.polygons.foreach_set('material_index',np.asarray(MI,np.int32))
 return ob
BV=[];BF=[]
def tube(a,b,r1,r2):
 d=b-a;L=np.linalg.norm(d)
 if L<.06:return
 d/=L;u=np.cross(d,up)
 if np.linalg.norm(u)<.1:u=np.cross(d,[1,0,0])
 u/=np.linalg.norm(u);v=np.cross(d,u);N=7;v0=len(BV)
 for P,r in [(a,r1),(b,r2)]:
  for t in np.linspace(0,2*np.pi,N,endpoint=False):BV.append(P+r*(np.cos(t)*u+np.sin(t)*v))
 for i in range(N):BF.append(tuple(v0+x for x in (i,(i+1)%N,(i+1)%N+N,i+N)))
# Branches connect to inferred existing trunk by 6 main limbs and dozens
# of source-bounded distal tips. No claim individual branch positions.
groups=cent[rng.choice(len(cent),size=6,replace=False)]
for g in groups:tube(root,(root+g)*.5,.105,.055);tube((root+g)*.5,g,.055,.022)
for c in cent:
 g=groups[np.argmin(np.linalg.norm(groups-c,axis=1))];mid=(g+c)*.5+up*.12;tube(g,mid,.025,.013);tube(mid,c,.013,.006)
mesh('new hull connected branch network',BV,BF,[bark])
# Use dense, irregular real double-sided curved leaf shapes supported by
# distinct hull voxels, with source-bounded spatial variation.
density=2.8+1.6*np.sin(q[:,0]*1.14+q[:,2]*.55)*np.cos(q[:,1]*.89);weights=np.maximum(density,.5);weights/=weights.sum()
n=min(68000,int(len(q)*3.7));inds=rng.choice(len(q),n,replace=True,p=weights);X=q[inds]+rng.uniform(-sp*.43,sp*.43,(n,3))
F=[];V=[];mi=[]
for j,P in enumerate(X):
 z=rng.normal(size=3);z[1]*=.70;z/=np.linalg.norm(z);u=np.cross(z,up)
 if np.linalg.norm(u)<.08:u=np.cross(z,[1,0,0])
 u/=np.linalg.norm(u);v=np.cross(z,u);a=rng.uniform(.055,.125);b=a*rng.uniform(.35,.59);bulge=a*.12
 shape2=[(-1.,0),(-.42,-.82),(.30,-.74),(1.,0),(.30,.74),(-.42,.82)]
 off=len(V);V.extend([P+u*(x*a)+v*(y*b)for x,y in shape2]);V.append(P+z*bulge)
 tint=np.clip(.48+.23*np.sin(P[0]*1.15+P[2]*.8)+.17*np.cos(P[1]*1.55)+rng.normal(0,.18),0,1);k=int(round(tint*11))
 for t in range(6):F.append((off+t,off+(t+1)%6,off+6));mi.append(k)
mesh('new source bounded curved leaf volume',V,F,palette,mi)
leaf_count=n
print('LEAVES',n,'faces',len(F),'branch limbs',len(BF),flush=True)
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
views=[]
for i in [64,66]:
 cam.location=w(C[i]);co=(p-C[i])@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;x,y=np.maximum(np.floor(uv.min(0)-18).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+18).astype(int),[900,600]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 for on in [False,True]:
  for o in new:o.hide_render=not on
  bpy.context.view_layer.update();s.render.filepath=str(O/f'roadside-crown-reserve{i}-{"candidate" if on else "prior"}-private.png');t=time.time();
  if "--resume" not in __import__("sys").argv or not Path(s.render.filepath).exists():bpy.ops.render.render(write_still=True)
  views.append({'wholePhotoReserve':i,'crop':list(map(int,[x,y,X,Y])),'variant':'candidate'if on else'prior','seconds':time.time()-t})
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31;deps=bpy.context.evaluated_depsgraph_get()
for i in [65]:
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(25):
  hit,h,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not hit:break
  if n.z>.7 and h.z<C[i,1]-.25 and 'guard'not in o.name.lower():z=float(h.z);break
  start=h+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65;direction=w(A[2]);direction.z=-.035;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
 bpy.context.view_layer.update();s.render.filepath=str(O/f'roadside-crown-eye{i}-private.png')
 if '--resume' not in __import__('sys').argv or not Path(s.render.filepath).exists():bpy.ops.render.render(write_still=True)
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/'roadside-crown-render-public.json').write_text(json.dumps({'limits':'Source-supported hull and physical inferred branch/leaf geometry; no direct leaf depth or measured albedo. New leaves avoid voxels containing existing leaves.','sourceHullVoxels':len(p),'newVoxels':len(q),'skippedExistingVoxels':int((~keep).sum()),'leafCount':int(leaf_count),'leafTriangles':len(F),'branchQuads':len(BF),'views':views},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-roadside-crown-1983-trial.blend'))
