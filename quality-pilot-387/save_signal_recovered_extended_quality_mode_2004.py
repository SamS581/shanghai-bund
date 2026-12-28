"""Integrate physically grounded scanned scenic visitors and captured closed walk.
Validate five phase samples, route/river mesh fingerprints, and all ground probes."""
import bpy,numpy as np,sys,json,runpy,hashlib
from mathutils import Vector
from pathlib import Path
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';mode,features,out=sys.argv[-3:];assert mode in ('day','dusk','night');features=set(features.split(','));assert features<=set(('lower','peak','companion','crowd','heritage','lamps','soft','boat'))
names=['1656 upper path scoped to fitted landward edge','1651 retaining edges and inferred non-notch guard','2004 C-D measured straight guard diagnostic','2004 curved mid balcony front guard diagnostic','2004 sloping rear panel diagnostic','2004 source rectified rear panel sign diagnostic','2004 inferred connected right lamp stone plinth diagnostic','2004 source right lantern diagnostic','2004 right plinth continuous masonry receiver diagnostic','2004 source-observed red scenic lifebuoy diagnostic','2004 inferred C inlet guard join diagnostic','2004 inferred right stone plinth guard join diagnostic','2004 inferred local curved retaining edge diagnostic']
def h(n):
 o=bpy.data.objects[n];m=o.data;v=np.array([tuple(o.matrix_world@x.co)for x in m.vertices],dtype='<f4');f=np.array([k for x in m.polygons for k in x.vertices],dtype='<i4');uv=b''.join(np.array([tuple(q.uv)for q in l.data],dtype='<f4').tobytes()for l in m.uv_layers);return hashlib.sha256(v.tobytes()+f.tobytes()+uv).hexdigest()

names.append('2004 supported near-river geometric ripple pilot')
prior={n:h(n) for n in names}
s=bpy.context.scene
C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']; W=lambda q: Vector((q[0],-q[2],q[1]))
def probes():
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();output=[]
 for i in range(44,88):
  p=W(C[i]);t=W(C[i+1])-p;t.z=0
  if t.length<.05:continue
  t.normalize();lat=Vector((-t.y,t.x,0))
  for offset in (-.60,0.,.60):
   q=p+lat*offset+Vector((0,0,2.));g=None
   for _ in range(35):
    hit,l,n,ix,o,ma=s.ray_cast(deps,q,Vector((0,0,-1)),distance=12)
    if not hit:break
    if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):
     g=l;name=o.name;break
    q=l+Vector((0,0,-.025))
   if g is None:continue
   eye=g+Vector((0,0,1.65));clear=[]
   for di in (t,-t,lat,-lat):
    hit,l,n,ix,o,ma=s.ray_cast(deps,eye,di,distance=.30)
    clear.append(not hit)
   output.append((i,offset,name,tuple(round(x,5)for x in g),clear))
 return output
# Test all five reference phases before and after the animated visitor.
# Each actual probe ground and clearance result must remain identical.
phases=(1,85,169,253,338)
def phase_probes():
 result={}
 for frame in phases:
  s.frame_set(frame)
  result[frame]=probes()
 return result
before=phase_probes();assert all(len(p)>=10 for p in before.values())
s.frame_set(1)
# Restore the selected earlier public-reference improvements after the recovered
# combined scene has passed its reserve and walking tests. No source plane.
r={}
if 'lower' in features:r['lowerShoulders']=runpy.run_path(str(root/'build_signal_western_citic_lower_2004.py'))['build'](mode)
if 'peak' in features:r['peakedTower']=runpy.run_path(str(root/'build_signal_northern_peak_2004.py'))['build'](mode)
if 'companion' in features:r['peakCompanion']=runpy.run_path(str(root/'build_signal_northern_peak_companion_2004.py'))['build'](mode)
if 'boat' in features:r['scenicBoat']=runpy.run_path(str(root/'build_signal_moored_vessel_front_scenic_2004.py'))['build'](mode)
if 'crowd' in features:r['southCrowd']=runpy.run_path(str(root/'build_signal_south_visible_crowd_broad_2004.py'))['build']()
if 'heritage' in features and mode=='night':
 runpy.run_path(str(root/'audit_signal_heritage_front_materials_2004.py'))
 r['asiaUpper']=runpy.run_path(str(root/'build_signal_asia_night_upper_source_2004.py'))['build'](registered=True)
 r['contemporary']=runpy.run_path(str(root/'build_signal_historic_night_contemporary_2004.py'))['build']()
if 'heritage' in features:r['unsupportedProxyCleanup']=runpy.run_path(str(root/'build_signal_south_proxy_cleanup_2004.py'))['build']()
if 'lamps' in features:
 if mode=='night':runpy.run_path(str(root/'audit_signal_distant_lamp_ground_2004.py'))
 D=json.load(open(R/'heritage-night-public-references/distant-lamp-ground-audit-private.json'));assert len(D['accepted'])>0
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
 for q in D['accepted']:
  p=np.array(q['worldTop']);ground=np.array(q['ground']);loc=Vector((p[0],p[1],p[2]+10));g=None
  for _ in range(40):
   ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=25)
   if not ok:break
   if n.z>.55 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving','mapped terrain','public bank','public northern','bank ribbon','raised bank')):
    g=l;break
   loc=l+Vector((0,0,-.02))
  assert g is not None and np.linalg.norm(np.asarray(g)-ground)<.05
 r['scenicLamps']=runpy.run_path(str(root/'build_signal_distant_scenic_lamps_2004.py'))['build']()
 r['verifiedGroundPoints']=len(D['accepted'])
if 'soft' in features and mode=='night':r['soft']=runpy.run_path(str(root/'build_signal_night_fixture_pool_softening_2004.py'))['build']()
after=phase_probes()
assert prior=={n:h(n) for n in names}
assert before==after,[(frame,a,b)for frame in phases for a,b in zip(before[frame],after[frame])if a!=b][:3]
assert all(len(before[frame])==108 for frame in phases)
# The shape animation is absolute and cyclic. Keep the existing idle assets'
# animation data unchanged. Save at phase one for a repeatable neutral view.
s.frame_set(1)
r.update(mode=mode,unchangedRouteAndRiverObjects=len(names),unchangedProbeCount=sum(map(len,before.values())),phases=list(phases))
(R/f'recovered-extended-quality-{mode}-integration-private.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
out=Path(out);assert out.name.endswith('-trial.blend');bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)

