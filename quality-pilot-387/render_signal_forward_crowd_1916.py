"""Add optional source-density anonymous visual crowd on physically ray-checked west promenade.
Existing licensed scan collections only; no identity reconstruction or literal copy.
No movement/pathfinding claim. Central walking strip remains open, no ferry expansion.
"""
import bpy,numpy as np,json,time,math,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-anonymous-crowd-1915';s=bpy.context.scene;c=s.camera
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];patch=bpy.data.objects['1876 fixed forward waterfront scene'];bpy.context.view_layer.update()
props=json.load(open(O/'crowd-layout-public.json'));refs=[o for o in s.objects if o.name.startswith('1733 anonymous source-density visitor') and o.instance_type=='COLLECTION'];assert refs
pool={}
for ref in refs:
 col=ref.instance_collection
 if col.name in pool:continue
 vs=[]
 for ob in col.all_objects:
  if ob.type=='MESH':vs.extend([tuple(ob.matrix_world@Vector(v)-col.instance_offset)for v in ob.bound_box])
 if not vs:continue
 vv=np.asarray(vs);mn=vv.min(0);mx=vv.max(0);h=(mx[2]-mn[2])*float(ref.scale.z)
 if 1.40<=h<=2.10 and (mx[0]-mn[0])*float(ref.scale.x)<1.65 and (mx[1]-mn[1])*float(ref.scale.y)<1.65:pool[col.name]=(ref,col,mn,mx,h)
assert len(pool)>=5,len(pool)
def w(v):return Vector((v[0],-v[2],v[1]))
def xyz(v):return np.array([v.x,v.z,-v.y])
def support_obj(ob,p):
 iv=ob.matrix_world.inverted();ok,loc,no,ix=ob.ray_cast(iv@w([p[0],10,p[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.)
 if not ok:return None
 mi=ob.data.polygons[ix].material_index
 if ob==patch and mi not in (2,3):return None
 normal=ob.matrix_world.to_3x3()@no
 if normal.normalized().z<.86:return None
 return float((ob.matrix_world@loc).z),ob.name,int(mi)
def support(p):
 q=[x for x in [support_obj(deck,p),support_obj(patch,p)]if x]
 if not q:return None
 z,name,mi=max(q)
 # Verify actual scene ray, not just isolated deck; reject if rails, trees, people or other geometry are above it.
 dg=bpy.context.evaluated_depsgraph_get();ok,loc,no,idx,ob,mat=s.ray_cast(dg,w([p[0],9,p[1]]),Vector((0,0,-1)),distance=30)
 if not ok or abs(loc.z-z)>.04 or ob.name not in (deck.name,patch.name):return None
 return z,name,mi
existing=[]
for ob in s.objects:
 if ob.instance_type=='COLLECTION' and not ob.hide_render and any(x in ob.name.lower()for x in ['visitor','person','pedestrian']):
  if any(col.hide_render for col in ob.users_collection):continue
  existing.append(np.array([ob.location.x,-ob.location.y]))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=800;s.render.resolution_y=500;c.data.lens=36*620/1050
def eye(xz,heading,up=.65):
 q=support_obj(deck,xz);assert q
 C=np.array([xz[0],q[0]+1.65,xz[1]]);target=C+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();return C.tolist()
def render(name,xz,heading):
 C=eye(xz,heading);s.render.filepath=str(O/f'{name}.png');now=time.time();bpy.ops.render.render(write_still=True);return {'label':name,'cameraXYZ':C,'seconds':time.time()-now}
report={'limits':'Physical standing support from exact deck geometry, central captured walking strip clear. Synthetic static scanned visitor instances; shape/scale/source density approximate. Optional visual population only; no dynamics/actual people reconstruction.','availableStandingAssetCollections':len(pool),'preexistingVisibleVisitorOrigins':len(existing),'placements':[],'rejects':[],'actualViews':[]}
coll=bpy.data.collections.new('1916 Optional anonymous forward promenade visitors');s.collection.children.link(coll)
rng=np.random.default_rng(1916);used=[];keys=list(pool)
for i,p in enumerate(props['placements']):
 x,z=map(float,p['worldXZ']);root=np.array([x,z])
 if any(np.linalg.norm(root-q)<1.15 for q in existing):report['rejects'].append({'index':i,'reason':'pre-existing visitor clearance'});continue
 # Preserve exact camera positions and the center of the measured walking lane.
 if any(np.linalg.norm(root-np.array(v))<2.0 for v in [[240.,582.3],[242.58,581.85],[249.,588.5]]):report['rejects'].append({'index':i,'reason':'eye clearance'});continue
 sup=support(root)
 if not sup:report['rejects'].append({'index':i,'reason':'no valid unoccluded stone support'});continue
 gy,src,mi=sup
 nearest={}
 for key in keys:
  d=[np.linalg.norm(root-np.array(u['worldXZ']))for u in used if u['asset']==key];nearest[key]=min(d)if d else 1000.
 best=max(nearest.values());opts=[k for k,v in nearest.items()if v>=best-1.0];k=opts[int(rng.integers(len(opts)))];ref,col,mn,mx,h=pool[k]
 ob=bpy.data.objects.new(f'1916 optional anonymous visitor {i:02}',None);ob.instance_type='COLLECTION';ob.instance_collection=col;coll.objects.link(ob);ob.scale=ref.scale*float(p['scale']);ob.rotation_euler=(0,0,-float(p['headingRad'])+math.pi/2);ob.location=(x,-z,gy-mn[2]*ob.scale.z+.009);ob.hide_render=False
 existing.append(root);used.append({'asset':k,'worldXZ':[x,z],'standingY':gy,'estimatedHeightM':h*p['scale'],'supportObject':src,'supportMaterialIndex':mi,'rootClearanceM':.009,'object':ob.name,'location':list(ob.location),'rotation':list(ob.rotation_euler),'scale':list(ob.scale)})
report['placements']=used;report['placedCount']=len(used);report['countByBand']={str(lo):int(sum(lo<((np.array(u['worldXZ'])-np.array(props['mastOriginXZ']))@np.array(props['alongXZ']))<hi for u in used)) for lo,hi,k in props['targetBands']}
report['minimumSeparationM']=float(min(np.linalg.norm(np.array(u['worldXZ'])-np.array(v['worldXZ']))for i,u in enumerate(used)for v in used[:i]))if len(used)>1 else None
same=[np.linalg.norm(np.array(u['worldXZ'])-np.array(v['worldXZ']))for i,u in enumerate(used)for v in used[:i]if u['asset']==v['asset']];report['minimumRepeatedAssetSeparationM']=float(min(same))if same else None
(O/'crowd-render-public.json').write_text(json.dumps(report,indent=2));assert len(used)>=15,report
bpy.context.view_layer.update()
coll.hide_render=True;bpy.context.view_layer.update();report['actualViews'].append(render('forward-baseline',[240.,582.3],[.57,.82]))
coll.hide_render=False;bpy.context.view_layer.update()
report['actualViews'].append(render('forward-candidate',[240.,582.3],[.57,.82]))
report['actualViews'].append(render('translated-candidate',[242.58,581.85],[.57,.82]))
(O/'crowd-render-public.json').write_text(json.dumps(report,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-forward-optional-crowd-1916.blend'))
