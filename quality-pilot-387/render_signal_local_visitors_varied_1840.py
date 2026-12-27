"""Render synthetic anonymous visitors with existing licensed scanned asset collections.
Density from coarse training snapshot counts; no real person identity or reconstructed appearance.
Keep observed camera path clear and raycast actual deck at each placement.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-local-crowd-audit-1836';O=J/'signal-local-visitors-1840';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
props=json.load(open(A/'visitor-layout-private.json'));refs=[o for o in s.objects if o.name.startswith('1733 anonymous source-density visitor') and o.instance_type=='COLLECTION'];assert refs
# Reuse existing collection geometry and source asset transforms; check actual standing dimensions.
pool={}
for ref in refs:
 col=ref.instance_collection
 if col.name in pool:continue
 vs=[]
 for ob in col.all_objects:
  if ob.type=='MESH':
   vs.extend([tuple(ob.matrix_world@Vector(v)-col.instance_offset) for v in ob.bound_box])
 if not vs:continue
 vv=np.asarray(vs);mn=vv.min(0);mx=vv.max(0);h=(mx[2]-mn[2])*float(ref.scale.z)
 if 1.40<=h<=2.10 and (mx[0]-mn[0])*float(ref.scale.x)<1.65 and (mx[1]-mn[1])*float(ref.scale.y)<1.65:
  pool[col.name]=(ref,col,mn,mx,h)
assert len(pool)>=5,len(pool)
rng=np.random.default_rng(1839);keys=list(pool);used=[];report={'limits':'Illustrative static anonymous scanned visitor instances, existing source-licensed asset collections. No individual identities or photographic person reconstruction from Mapillary. Exact deck ray supports and capture-position clearance checked; dynamic pathfinding not yet implemented. Source snapshot density approximated, not exact crowd count.','availableStandingAssetCollections':len(pool),'placements':[],'actualViews':[]}
def w(v):return Vector((v[0],-v[2],v[1]))
def ground(x,z):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([x,9,z]),inv.to_3x3()@Vector((0,0,-1)),distance=30.)
 return float((deck.matrix_world@p).z)if ok else None
for i,p in enumerate(props):
 x,y,z=p['worldXYZ'];gy=ground(x,z)
 if gy is None:continue
 # Different poses of the same source model must not look like clones nearby.
 import re
 def group(k):
  m=re.search(r'HSR[0-9]+',k);return m.group(0)if m else k
 def separation(k):
  d=[np.linalg.norm(np.array(q['worldXYZ'])[[0,2]]-[x,z])for q in used if group(q['asset'])==group(k)]
  return min(d)if d else 1000.
 scores=np.array([separation(k)for k in keys]);best=np.max(scores);opts=[k for k,d in zip(keys,scores)if d>=max(8,best-1.5)]or [keys[int(np.argmax(scores))]]
 k=opts[int(rng.integers(len(opts)))];ref,col,mn,mx,h=pool[k]
 ob=bpy.data.objects.new(f'1840 synthetic visitor {i:02}',None);ob.instance_type='COLLECTION';ob.instance_collection=col;s.collection.objects.link(ob);ob.scale=ref.scale*p['scale'];ang=-p['headingRad']+math.pi/2
 ob.rotation_euler=(0,0,ang);ob.location=(x,-z,gy-mn[2]*ob.scale.z+.009);ob.hide_render=False
 # feet bottom of exact asset AABB at deck height plus 9mm; per-foot pose not guaranteed.
 used.append({'asset':k,'worldXYZ':[x,gy,z],'estimatedHeightM':h*p['scale'],'captureClearanceM':p['worldClearanceFromCapturedPositionsM'],'groundAgreementM':abs(gy-y)})
report['placements']=used
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=40;s.cycles.adaptive_threshold=.09;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
def eye(xz,heading,up=.65):
 gy=ground(*xz);assert gy is not None
 loc=np.array([xz[0],gy+1.65,xz[1]]);q=loc+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(loc);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();return loc.tolist()
for name,xz,heading in [('west',[242.58,581.85],[-1,.32]),('forward',[240.,582.3],[.57,.82]),('river',[249.,588.5],[.94,-.16])]:
 p=eye(xz,heading);s.render.filepath=str(O/f'{name}.png');t=time.time();bpy.ops.render.render(write_still=True);report['actualViews'].append({'label':name,'cameraXYZ':p,'seconds':time.time()-t});(O/'visitor-render-public.json').write_text(json.dumps(report,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-anonymous-visitors-1840.blend'))
