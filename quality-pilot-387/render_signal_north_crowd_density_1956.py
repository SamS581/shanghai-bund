"""Optional anonymous source-density crowd to fill visibly empty northern strip.
Existing licensed scanned assets only, no specific person reconstruction.
Check actual standing support and clearance, preserve capture spine. Static preview,
not a dynamic walking simulation. Hide optional collection by default after renders."""
import bpy,json,numpy as np,time,math,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-crowd-1953';P=json.load(open(O/'north-crowd-density-plan-public.json'));A=J/'signal-reintegrated-context-1941';Q=json.load(open(A/'north-context-reserve57-public.json'));s=bpy.context.scene;c=s.camera
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted();bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2]]
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618]);q=(D-origin)@t;ac=(D-origin)@n;order=np.argsort(q);q=q[order];ac=ac[order]
def w(P,y):return Vector((P[0],-P[1],y))
def support(P):
 v=w(P,12);ok,p,no,idx=ob.ray_cast(iv@v,iv.to_3x3()@Vector((0,0,-1)),distance=30)
 if not ok:return None
 y=float((ob.matrix_world@p).z);hit,loc,normal,idx,top,_=s.ray_cast(deps,v,Vector((0,0,-1)),distance=30)
 if not hit or (top.original!=ob.original and abs(loc.z-y)>.04):return None
 return y
refs=[o for o in s.objects if o.instance_type=='COLLECTION' and ('anonymous standing visitor' in o.name.lower() or 'anonymous source-density visitor' in o.name.lower())];pool={}
for a in refs:
 col=a.instance_collection
 if col.name in pool:continue
 V=[]
 for ob0 in col.all_objects:
  if ob0.type=='MESH':V.extend([tuple(ob0.matrix_world@Vector(v)-col.instance_offset)for v in ob0.bound_box])
 if not V:continue
 v=np.asarray(V);mn=v.min(0);mx=v.max(0);h=(mx[2]-mn[2])*float(a.scale.z)
 if 1.42<=h<=2.05 and max((mx[:2]-mn[:2])*np.asarray(a.scale)[:2])<1.55:
  pool[col.name]=(a,col,mn,mx,h)
assert len(pool)>=8,len(pool)
current=[]
for a in s.objects:
 if a.hide_render or any(col.hide_render for col in a.users_collection):continue
 if any(x in a.name.lower()for x in ['visitor','pedestrian','person'])and a.type in ('MESH','EMPTY'):current.append(np.array([a.matrix_world.translation.x,-a.matrix_world.translation.y]))
coll=bpy.data.collections.new('1956 optional anonymous northern promenade crowd');s.collection.children.link(coll)
rng=np.random.default_rng(1956);sites=[];reject=[]
for i,v in enumerate(P['plans']):
 X=np.array(v['worldXZ']);ground=support(X)
 if ground is None:reject.append({'i':i,'reason':'no direct top deck support'});continue
 if min(np.linalg.norm(D-X,axis=1))<2.7 or abs((X-origin)@n-np.interp((X-origin)@t,q,ac))<3.2:reject.append({'i':i,'reason':'walking strip clearance'});continue
 if current and min(np.linalg.norm(X-y)for y in current)<1.05:reject.append({'i':i,'reason':'actor separation'});continue
 # asset spacing: choose the farthest-separated same scan prototype.
 sep={k:min([np.linalg.norm(X-np.array(z['worldXZ'])) for z in sites if z['asset']==k] or [1000])for k in pool}
 m=max(sep.values());opts=[k for k,d in sep.items()if d>=m-.7];key=opts[int(rng.integers(len(opts)))];ref,col,mn,mx,h=pool[key]
 a=bpy.data.objects.new(f'1956 optional north anonymous visitor {i:02}',None);a.instance_type='COLLECTION';a.instance_collection=col;coll.objects.link(a);a.scale=ref.scale*float(v['scale']);a.rotation_euler=(0,0,-float(v['headingRad'])+math.pi/2);a.location=(float(X[0]),-float(X[1]),ground-float(mn[2])*a.scale.z+.008);current.append(X)
 sites.append({'object':a.name,'asset':key,'worldXZ':X.tolist(),'groundY':ground,'heightM':h*v['scale'],'position':list(a.location),'rotation':list(a.rotation_euler),'scale':list(a.scale),'sourceQ':v['q'],'sourceAcross':v['across'],'centerClearanceM':v['centerClearanceM']})
assert len(sites)>=16,(len(sites),reject)
bpy.context.view_layer.update()
for v in sites:v['matrixSHA256']=hashlib.sha256(np.asarray(bpy.data.objects[v['object']].matrix_world,dtype='<f4').tobytes()).hexdigest()
rep={'limits':'Optional static source-density anonymous scanned actors, no reconstruction of specific people. Actual upper-deck support and 6.4m center strip kept clear at placement. Repeated scans remain static; no dynamics/lifelike crowd claim.','placedCount':len(sites),'assetCollectionCount':len(pool),'placements':sites,'rejects':reject,'minSameAssetDistanceM':float(min(np.linalg.norm(np.array(x['worldXZ'])-np.array(y['worldXZ']))for i,x in enumerate(sites)for y in sites[:i] if x['asset']==y['asset']))if len(set(x['asset']for x in sites))<len(sites) else None,'views':[]}
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def W(p):return Vector((p[0],-p[2],p[1]))
def render(name):
 s.render.filepath=str(O/(name+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t0});(O/'north-crowd-render-public.json').write_text(json.dumps(rep,indent=2))
def eye(sta):
 across=np.interp(sta,q,ac);p=origin+sta*t+across*n;v=w(p,12);ok,k,no,idx=ob.ray_cast(iv@v,iv.to_3x3()@Vector((0,0,-1)),distance=30);assert ok;Y=float((ob.matrix_world@k).z);P=np.array([p[0],Y+1.65,p[1]]);f=np.array([-t[0],.02,-t[1]]);c.location=W(P);c.rotation_euler=(W(P+25*f)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=840;s.render.resolution_y=525;c.data.lens=36*620/1050
# Baseline and candidate same camera, then translated and photo holdout.
coll.hide_render=True;bpy.context.view_layer.update();eye(12.0);render('eye-north-before')
coll.hide_render=False;bpy.context.view_layer.update();eye(12.0);render('eye-north-crowd')
eye(-5.);render('eye-north-translated-crowd')
c.location=W(Q['C']);c.rotation_euler=(W(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];render('source57-crowd')
coll.hide_render=True;bpy.context.view_layer.update();rep['optionalHiddenDefault']=True;(O/'north-crowd-render-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-optional-density-1956.blend'))
