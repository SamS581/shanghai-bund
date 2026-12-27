"""Correct existing standing scan roots to the actual deck; optional locally density-matched population.
Keep any seated or ground outside revised deck unchanged. Do not infer personal identity."""
import bpy,numpy as np,json,time,math,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-visitor-grounding-1862';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ('dusk','day','night')
s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
audit=json.load(open(J/'signal-existing-visitor-support-1861/visitor-support-public.json'))['rows']
def w(q):return Vector((q[0],-q[2],q[1]))
def ground(x,z):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([x,9,z]),inv.to_3x3()@Vector((0,0,-1)),distance=30.)
 return float((deck.matrix_world@p).z)if ok else None
def low(ob):
 col=ob.instance_collection
 vs=[ob.matrix_world@(o.matrix_world@Vector(v)-col.instance_offset) for o in col.all_objects if o.type=='MESH' and not o.hide_render for v in o.bound_box]
 return min(v.z for v in vs)
fixed=[]
for q in audit:
 if q['deckY'] is None or not q['standing']:continue
 ob=bpy.data.objects[q['name']];assert ob.instance_type=='COLLECTION' and not ob.hide_render
 x,z=ob.location.x,-ob.location.y;gy=ground(x,z);assert abs(gy-q['deckY'])<1e-5
 gap=low(ob)-gy;assert abs(gap-q['deckFootGapM'])<1e-5
 move=.009-gap;ob.location.z+=move;bpy.context.view_layer.update();after=low(ob)-gy;assert abs(after-.009)<1e-5
 fixed.append({'object':ob.name,'XZ':[float(x),float(z)],'beforeFootGapM':float(gap),'rootTranslationY':float(move),'afterFootGapM':float(after)})
# Reuse the selected CP908 varied local crowd with exact existing asset collections, without importing duplicates.
layout=json.load(open(J/'signal-local-crowd-audit-1836/visitor-layout-private.json'))
prior=json.load(open(J/'signal-local-visitors-1840/visitor-render-public.json'))['placements'];assert len(prior)==len(layout)==24
refs={}
for ref in s.objects:
 if ref.name.startswith('1733 anonymous source-density visitor') and ref.instance_type=='COLLECTION':
  refs.setdefault(ref.instance_collection.name,ref)
# 19 extra roots plus 5 existing on deck; greedy prioritize far from already grounded existing roots.
picked=[];occup=np.array([q['XZ']for q in fixed]);cand=list(range(24))
while len(picked)<19 and cand:
 scored=[]
 for i in cand:
  x,z=np.array(prior[i]['worldXYZ'])[[0,2]];nearest=float(np.min(np.linalg.norm(occup-[x,z],axis=1)))
  scored.append((nearest,i))
 dist,i=max(scored);cand.remove(i)
 if dist<1.22:break
 picked.append(i);occup=np.vstack([occup,np.array(prior[i]['worldXYZ'])[[0,2]]])
pop=bpy.data.collections.new('1862 optional locally density matched visitors');s.collection.children.link(pop)
popInfo=[]
for i in sorted(picked):
 p=layout[i];pr=prior[i];asset=pr['asset'];ref=refs[asset];col=ref.instance_collection
 x,z=np.array(pr['worldXYZ'])[[0,2]];gy=ground(x,z);assert gy is not None and abs(gy-pr['worldXYZ'][1])<1e-5
 ob=bpy.data.objects.new(f'1862 optional anonymous visitor {i:02}',None);ob.instance_type='COLLECTION';ob.instance_collection=col;pop.objects.link(ob)
 ob.scale=ref.scale*p['scale'];ob.rotation_euler=(0,0,-p['headingRad']+math.pi/2);ob.location=(x,-z,gy);bpy.context.view_layer.update();ob.location.z+=gy+.009-low(ob);bpy.context.view_layer.update()
 gap=low(ob)-gy;assert abs(gap-.009)<1e-5
 popInfo.append({'index':i,'asset':asset,'XZ':[float(x),float(z)],'rootXYZ':[float(ob.location.x),float(ob.location.z),float(-ob.location.y)],'rotationZ':float(ob.rotation_euler.z),'scale':list(ob.scale),'footGapM':float(gap),'captureClearanceM':pr['captureClearanceM']})
report={'mode':mode,'limits':'Bounds-grounded anonymous standing collection instances, not independent foot IK or verified dynamic crowd. Existing 5 deck-supported standing roots corrected; other levels/benches unchanged. Optional static population kept as a separate toggleable collection.','existingGrounded':fixed,'optional':popInfo,'totalIfEnabled':len(fixed)+len(popInfo),'minRootSeparationM':float(min(np.linalg.norm(a-b)for i,a in enumerate(occup)for b in occup[i+1:])),'views':[]}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=40;s.cycles.adaptive_threshold=.11;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
def eye(xz,target=None,heading=None):
 gy=ground(*xz);assert gy is not None
 q=np.array([xz[0],gy+1.65,xz[1]])
 t=np.array([target[0],q[1]+target[1],target[2]])if target is not None else q+np.array([heading[0]*25,.65,heading[1]*25])
 c.location=w(q);c.rotation_euler=(w(t)-c.location).to_track_quat('-Z','Y').to_euler();return q.tolist()
def render(label,cap,enabled):
 pop.hide_render=not enabled;pop.hide_viewport=not enabled;bpy.context.view_layer.update();s.render.filepath=str(O/f'{mode}-{label}.png');t=time.time();bpy.ops.render.render(write_still=True);report['views'].append({'label':label,'eyeXYZ':cap,'optionalEnabled':enabled,'seconds':time.time()-t})
if mode=='dusk':
 cap=eye([242.58,581.85],target=[166,4,585]);render('grounded-existing',cap,False);render('with-optional',cap,True)
 cap=eye([240.,582.3],heading=[.57,.82]);render('forward-optional',cap,True)
else:
 cap=eye([242.58,581.85],target=[166,4,585]);render('grounded-existing',cap,False);render('with-optional',cap,True)
# Save optional collection disabled for default; enable it in user scene if desired.
pop.hide_render=True;pop.hide_viewport=True
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-grounded-visitors-1862.blend'));(O/f'{mode}-grounding-public.json').write_text(json.dumps(report,indent=2))
