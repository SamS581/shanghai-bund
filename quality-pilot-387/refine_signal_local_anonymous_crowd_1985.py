"""Source-density optional crowd in this local Bund cell. Existing licensed
anonymous photogrammetric collection assets only, no matching or tracking
specific people. Ground, edge, obstacle, spacing and walking strip
checks; static artistic preview, not dynamics or navigation certification."""
import bpy,numpy as np,json,time,math,hashlib
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera;deps=bpy.context.evaluated_depsgraph_get()
raw=json.load(open(O/'local-crowd-space-private.json'));rng=np.random.default_rng(1984)
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618])
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2]]
def w(v):return Vector((v[0],-v[2],v[1]))
def xyz(P,y):return Vector((P[0],-P[1],y))
def allowed(o,m,z,zone):
 if zone=='upper':return o in ['1656 upper path scoped to fitted landward edge','1792 connected graded photographic-pattern stone deck']and -3.2<z<-.8
 return -6.7<z<-5.8 and m and ((o in ['1637 continuous paving bands candidate','1658 unchanged measured local grade, joined material classes'] and any(k in m.lower()for k in ['granite','stone','sett'])) or (o=='1656 continuous graded mapped terrain' and m=='1656 inferred local pale plaza backing'))
def floor(P,zone,base=None):
 h,l,no,ix,o,ma=s.ray_cast(deps,xyz(P,12 if base is None else base+.45),Vector((0,0,-1)),distance=25 if base is None else 1.)
 if not h or no.z<.80:return None
 m=None
 try:
  me=o.evaluated_get(deps).data;m=me.materials[me.polygons[ix].material_index].name
 except:pass
 if not allowed(o.name,m,float(l.z),zone):return None
 return float(l.z),o.name
def clear(P,z,zone):
 # 0.40m footprint must be supported, and torso/head cannot intersect
 # nearby architecture, rail or vegetation. No real-person pose used.
 for dr in [[.32,0],[-.32,0],[0,.32],[0,-.32]]:
  q=floor(P+dr,zone,z)
  if q is None or abs(q[0]-z)>.12:return False
 for y in [.5,1.15,1.75]:
  for theta in np.linspace(0,2*np.pi,8,endpoint=False):
   ray=np.array([np.cos(theta),np.sin(theta)]);h,l,no,ix,o,ma=s.ray_cast(deps,xyz(P,z+y),Vector((ray[0],-ray[1],0)),distance=.43)
   if h:return False
 return True
refs=[o for o in s.objects if o.instance_type=='COLLECTION'and('anonymous standing visitor'in o.name.lower()or'anonymous source-density visitor'in o.name.lower())]
pool={}
for a in refs:
 col=a.instance_collection
 if col is None or col.name in pool:continue
 V=[]
 for b in col.all_objects:
  if b.type=='MESH':V.extend([tuple(b.matrix_world@Vector(v)-col.instance_offset)for v in b.bound_box])
 if not V:continue
 v=np.asarray(V);mn=v.min(0);mx=v.max(0);h=(mx[2]-mn[2])*float(a.scale.z)
 if 1.42<=h<=2.05 and max((mx[:2]-mn[:2])*np.asarray(a.scale)[:2])<1.55:pool[col.name]=(a,col,mn,h)
assert len(pool)>=8,len(pool)
current=[]
for a in s.objects:
 if a.hide_render or any(c.hide_render for c in a.users_collection):continue
 if a.instance_type=='COLLECTION' and any(x in a.name.lower()for x in ['visitor','pedestrian','person','actor']):
  p=np.array([a.matrix_world.translation.x,-a.matrix_world.translation.y]);current.append(p)
coll=bpy.data.collections['1984 optional local anonymous source-density visitors'];coll.hide_render=False;sites=json.load(open(O/'local-crowd-placement-private.json'));current.extend([np.array(x['worldXZ'])for x in sites]);initialCount=len(sites);rejects={};new=[]
# Source survey actual upper walkway has many people around q40–90.
# Use aggregate conservative scene-density goals, not per-person tracking.
bands=[(40,53,5),(53,65,7),(65,77,7),(77,91,7)]
def choose(a,b,count,zone):
 vals=[x for x in raw if a<=x['q']<b and allowed(x['object'],x['material'],x['groundM'],zone) and (zone!='lower' or x['offset']>3.5)]
 rng.shuffle(vals);done=0
 for v in vals:
  if done>=count:break
  if zone=='upper' and abs(v['offset'])<3.25:continue
  P=np.array(v['worldXZ'])+rng.uniform(-.22,.22,2)
  clearance=float(np.min(np.linalg.norm(D-P,axis=1)))
  if zone=='upper' and clearance<2.8:continue
  if current and min(np.linalg.norm(P-k)for k in current)<1.12:continue
  q=floor(P,zone)
  if q is None or not clear(P,q[0],zone):rejects['support_or_obstacle']=rejects.get('support_or_obstacle',0)+1;continue
  z,obj=q
  sep={k:min([np.linalg.norm(P-np.array(v0['worldXZ']))for v0 in sites if v0['asset']==k]or[1000])for k in pool};best=max(sep.values());options=[k for k,d in sep.items()if d>=best-.6];key=options[int(rng.integers(len(options)))];ref,col,mn,height=pool[key]
  a0=bpy.data.objects.new(f'1984 local anonymous visitor {len(sites):02d}',None);a0.instance_type='COLLECTION';a0.instance_collection=col;coll.objects.link(a0);sc=float(rng.uniform(.93,1.05));a0.scale=ref.scale*sc
  heading=float(np.arctan2(t[1],t[0])+rng.choice([0,np.pi])+rng.normal(0,.28));a0.rotation_euler=(0,0,-heading+math.pi/2);a0.location=(float(P[0]),-float(P[1]),z-float(mn[2])*a0.scale.z+.008)
  new.append(a0);sites.append({'object':a0.name,'asset':key,'worldXZ':P.tolist(),'groundM':z,'floorObject':obj,'zone':zone,'captureSpineDistanceM':clearance,'heightM':height*sc,'position':list(a0.location),'rotation':list(a0.rotation_euler),'scale':list(a0.scale)});current.append(P);done+=1
 return done
counts=[choose(45,56,3,'upper'),choose(56,65,3,'upper'),0,0];lower=choose(50,60,7,'lower')+choose(60,70,6,'lower')
assert lower>=7,(counts,lower)
print('CROWD',counts,lower,'pool',len(pool),'rejects',rejects,flush=True)
bpy.context.view_layer.update()
for v in sites:v['matrixSHA256']=hashlib.sha256(np.asarray(bpy.data.objects[v['object']].matrix_world,dtype='<f4').tobytes()).hexdigest()
(O/'local-crowd-refined-placement-private.json').write_text(json.dumps(sites,indent=2))
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.render.use_persistent_data=False;s.render.use_border=s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
views=[]
s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31
for i in [65,67]:
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(25):
  hit,h,no,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not hit:break
  if no.z>.7 and h.z<C[i,1]-.25 and 'guard'not in o.name.lower():z=float(h.z);break
  start=h+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65;direction=w(A[2]);direction.z=-.035;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
 for on in [True]:
  coll.hide_render=not on;bpy.context.view_layer.update();s.render.filepath=str(O/f'local-crowd-refined-eye{i}-{"candidate"if on else"prior"}-private.png');t0=time.time();bpy.ops.render.render(write_still=True);views.append({'walkingStation':i,'variant':'candidate'if on else'prior','eyeHeightM':1.65,'seconds':time.time()-t0})
# Actual reserved whole image, dynamic people differ; do not use image MAE
# as fidelity score. Evaluate crowd density and visual variety.
i=66;cam.location=w(C[i]);frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler();cam.data.lens=36*K[0,0]/1800;s.render.resolution_x=900;s.render.resolution_y=600
for on in [True]:
 coll.hide_render=not on;bpy.context.view_layer.update();s.render.filepath=str(O/f'local-crowd-refined-reserve66-{"candidate"if on else"prior"}-private.png');t0=time.time();bpy.ops.render.render(write_still=True);views.append({'wholePhotoReserve':i,'variant':'candidate'if on else'prior','seconds':time.time()-t0})
coll.hide_render=True;bpy.context.view_layer.update();cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
same=[np.linalg.norm(np.array(a['worldXZ'])-np.array(b['worldXZ']))for i,a in enumerate(sites)for b in sites[:i]if a['asset']==b['asset']]
out={'limits':'Optional static anonymous existing licensed scanned assets, conservative source-informed density, no person identification or tracking, no simulated gait or collision-certified navmesh.','additionalUpperCounts':counts,'additionalLowerCount':lower,'initialCount':initialCount,'total':len(sites),'assetPool':len(pool),'usedAssets':len(set(v['asset']for v in sites)),'minSameAssetDistanceM':float(min(same))if same else None,'minimumUpperSpineDistanceM':min(v['captureSpineDistanceM']for v in sites if v['zone']=='upper'),'supportAndObstacleRejected':rejects,'defaultHidden':True,'views':views}
(O/'local-crowd-refined-render-public.json').write_text(json.dumps(out,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-local-optional-crowd-refined-1985-trial.blend'))
