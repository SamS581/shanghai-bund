"""Anonymous local visitor placement from source lower-bound density, reusing
existing licensed HSRD collection instances. Not tracked individuals, no route
or collider edits. Static visual crowd, continuous central clearance reserved."""
import bpy,numpy as np,json,math,time
from pathlib import Path
from mathutils import Vector,Matrix
from collections import Counter
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-upper-crowd-density-1727';I=J/'signal-local-visitor-audit-1727';O=J/'signal-crowd-density-render-1733';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera;dg=bpy.context.evaluated_depsgraph_get();dens=json.load(open(A/'crowd-density-public.json'));inv=json.load(open(I/'actual-visitor-instances-private.json'));origin=np.array(dens['originXZ']);station=np.array(dens['stationAxisXZ']);river=np.array(dens['lateralPositiveRiverXZ']);ss,ll=dens['centerlineStationOffset'];rng=np.random.default_rng(1733)
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(v):return np.array([v[0],v[2],-v[1]],float)
def uv(xz):
 d=np.asarray(xz)-origin;a=d@station;b=d@river-np.interp(a,ss,ll);return float(a),float(b)
def X(a,b):return origin+station*a+river*(b+np.interp(a,ss,ll))
def hit(x,z,y0=4):
 h,p,n,i,o,T=s.ray_cast(dg,w([x,y0,z]),Vector((0,0,-1)),distance=15)
 if not h:return None
 return float(p.z),o.name,tuple(n)
allExisting=[];localExisting=[]
for k,g in inv['groups'].items():
 p=np.array(g['footXYZ']);a,b=uv(p[[0,2]])
 if g['height']<1.4 or g['height']>2.1:continue
 allExisting.append((p,k,g['height']))
 if 0<=a<=48 and -6<=b<=3 and -3.2<=p[1]<=-1.6:localExisting.append((p,k,a,b))
rootByName={x['name']:x for x in inv['roots']};byCollection={}
for k,g in inv['groups'].items():
 r=rootByName.get(k)
 if not r or 'HSRD' not in str(r['collection']) or r['hidden'] or not 1.4<=g['height']<=2.1:continue
 ob=bpy.data.objects.get(k)
 if ob is None or ob.instance_collection is None:continue
 # Relative local foot/bbox center offset of existing valid collection instance.
 delta=ob.matrix_world.inverted()@w(g['footXYZ'])
 byCollection.setdefault(r['collection'],{'offset':tuple(delta),'baseHeight':g['height']/max(ob.scale.z,1e-6),'collection':ob.instance_collection})
assert len(byCollection)>=8
existingLocalCollections=Counter(rootByName.get(x[1],{}).get('collection')for x in localExisting)
existingAllXY=[p[[0,2]]for p,k,h in allExisting];chosen=[];new=[];used=existingLocalCollections.copy()
# Source bins are sparsely observed; spread figures over edge bands rather than overfit exact image people.
# Total selected target 48 (22 original visible patch, expected +26), median source lower bound .101/m² over nominal432m².
target=48;need=max(0,target-len(localExisting));yawPath=math.atan2(-station[1],station[0]);weightedOffsets=[(-5.0,-3.0,.38),(-2.8,-1.30,.26),(1.35,2.7,.36)]
def valid(a,b):
 xz=X(a,b);z=hit(*xz)
 if not z or z[1]!='1656 upper path scoped to fitted landward edge':return None
 # preserve a continuous 1.8m clear centreline strip, additional .35m standing footprint margin
 if abs(b)<1.25:return None
 # ensure actual top-foot support and no nearby bench/rail/placeholders by perimeter ground rays
 ring=[hit(*(xz+.36*np.array([math.cos(t),math.sin(t)]))) for t in np.linspace(0,2*np.pi,8,endpoint=False)]
 if any(q is None or q[1]!=z[1] or abs(q[0]-z[0])>.095 for q in ring):return None
 if min([np.linalg.norm(xz-q)for q in existingAllXY+[v['xz']for v in chosen]]+[1e9])<.84:return None
 return np.array([xz[0],z[0],xz[1]])
# Seeded soft spatial balance; sample more near station bins with sparse existing groups.
for i in range(need):
 placed=False
 for t in range(2500):
  per=[sum(12*j<=r[2]<12*(j+1)for r in localExisting)+sum(12*j<=v['a']<12*(j+1)for v in chosen)for j in range(4)]
  weights=np.maximum(3,14-np.array(per)).astype(float);k=rng.choice(4,p=weights/weights.sum());a=rng.uniform(12*k+.35,12*(k+1)-.35);b0,b1,_=weightedOffsets[rng.choice(3,p=[.38,.26,.36])];b=rng.uniform(b0,b1);p=valid(a,b)
  if p is None:continue
  # avoid repeated identical model nearby, then choose least-used of diverse licensed collections
  keys=list(byCollection);nearSame=[]
  for key in keys:
   q0=[p0[[0,2]]for p0,name,h in allExisting if rootByName.get(name,{}).get('collection')==key]+[v['xz']for v in chosen if v['collection']==key]
   md=min([np.linalg.norm(p[[0,2]]-q)for q in q0]+[1e9]);nearSame.append(md)
  score=np.array([max(0.,6.-u)*3+used[key]+rng.uniform(0,1.3)for key,u in zip(keys,nearSame)]);key=keys[int(np.argmin(score))];proto=byCollection[key]
  scale=float(rng.uniform(.94,1.055));# diverse anonymous orientations, primarily looking along path or toward actual river
  yaw=float(yawPath+rng.choice([0,np.pi,np.pi/2,-np.pi/2],p=[.31,.31,.25,.13])+rng.normal(0,.27))
  q=bpy.data.objects.new(f'1733 anonymous source-density visitor {i:03d}',None);s.collection.objects.link(q);q.instance_type='COLLECTION';q.instance_collection=proto['collection'];q.rotation_euler=(0,0,yaw);q.scale=(scale,scale,scale);R=Matrix.Rotation(yaw,3,'Z');q.location=w(p)-R@(Vector(proto['offset'])*scale);new.append(q);used[key]+=1;chosen.append({'name':q.name,'xz':p[[0,2]],'footXYZ':p.tolist(),'a':a,'b':b,'collection':key,'heightM':proto['baseHeight']*scale,'nearestSameCollectionM':float(nearSame[keys.index(key)]),'supports':'exact upper-path centre/8 perimeter rays'});placed=True;break
 if not placed:break
bpy.context.view_layer.update();rep={'limits':'Anonymous source lower-bound density target, static representative figures reused from existing licensed HSRD collection assets; no photo identity, actual schedule, gait, animation or new navigation claim. Reserve densities from visible shoe contacts underestimate total pedestrians. Actual placement excludes centerline |offset|<1.25m and requires nine actual physical upper-path support rays. An actual collision system remains separate.','existingInFixed48x9Patch':len(localExisting),'targetTotal':target,'added':len(new),'total':len(localExisting)+len(new),'actualNominalDensity':(len(localExisting)+len(new))/432.,'uniqueAvailableCollections':len(byCollection),'uniqueAddedCollections':len(set(x['collection']for x in chosen)),'minNewCentreClearanceM':min([abs(x['b']) for x in chosen]+[999]),'binsAdded':{str(k):sum(12*k<=r['a']<12*(k+1)for r in chosen)for k in range(4)},'actualViews':[]}
(O/'crowd-placements-private.json').write_text(json.dumps([{k:v for k,v in x.items()if k!='xz'}for x in chosen],indent=2));(O/'crowd-local-render-public.json').write_text(json.dumps(rep,indent=2))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def look(C,T,W,H,F):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/W;s.render.resolution_x=W;s.render.resolution_y=H
def render(label,enabled):
 for o in new:o.hide_render=not enabled
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'crowd-local-render-public.json').write_text(json.dumps(rep,indent=2))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))};R=rows['2248926842645933'];assert R['role']=='appearance-reserve';look(R['candidateCameraLocalM'],[153,16,500],800,650,410);render('reserve2-candidate',True)
# Two real eye-height walking positions from established local camera and validated support, same camera baseline and after.
lamps=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'];q=lamps[0];C=np.array(q['xyz']);T=C.copy();T[[0,2]]+=station*20.;T[1]+=0.4;look(C,T,900,600,520);render('walkA-baseline',False);render('walkA-candidate',True)
q=lamps[1];C=np.array(q['xyz']);T=C.copy();T[[0,2]]-=station*20.;T[1]+=.4;look(C,T,900,600,520);render('walkB-baseline',False);render('walkB-candidate',True)
bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-local-crowd-candidate-1733.blend'))
