"""Integrate physically grounded scanned scenic visitors and captured closed walk.
Validate five phase samples, route/river mesh fingerprints, and all ground probes."""
import bpy,numpy as np,sys,json,runpy,hashlib
from mathutils import Vector
from pathlib import Path
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';mode,out=sys.argv[-2:];assert mode in ('day','dusk','night')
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
r={'nearCrowd':runpy.run_path(str(root/'build_signal_crowd_density_infill_2004.py'))['build']()}
r['idle']=runpy.run_path(str(root/'build_signal_scan_idle_motion_2004.py'))['build']()
r['scenicCrowd']=runpy.run_path(str(root/'build_signal_northern_scenic_crowd_2004.py'))['build']()
r['canopy']=runpy.run_path(str(root/'build_signal_northern_canopy_verge_dense_2004.py'))['build']()
r['westLeft']=runpy.run_path(str(root/'build_signal_northern_west_backdrop_trial_2004.py'))['build'](mode,ids=[744268772])
r['landmarkCenter']=runpy.run_path(str(root/'build_signal_northern_landmark_center_2004.py'))['build'](mode)
r['citic']=runpy.run_path(str(root/'build_signal_western_citic_2004.py'))['build'](mode)
r['hyattTwins']=runpy.run_path(str(root/'build_signal_northern_skyline_twin_adjacent_2004.py'))['build'](mode)
if mode=='dusk':r['farWater']=runpy.run_path(str(root/'build_signal_far_river_source_balance_2004.py'))['apply']('soft-satin')
if mode=='night':
 r['hyattNight']=runpy.run_path(str(root/'build_signal_hyatt_night_facades_2004.py'))['build'](.95,taper=True)
 r['skyHaze']=runpy.run_path(str(root/'build_signal_night_urban_sky_haze_2004.py'))['build']()
# The new local scene is rebuilt from the prior archived base. Replan
# against current positions rather than using a lost exact walk lane.
if mode=='day':
 runpy.run_path(str(root/'plan_signal_mocap_closed_walk_lane_2004.py'))
o,X,plan=runpy.run_path(str(root/'build_signal_real_mocap_closed_walk_2004.py'))['build']()
crowd=json.load(open(R/'northern-scenic-crowd-actual-plan-private.json'))
A=np.asarray(plan['ground'])[:,:2];B=np.asarray([q['position'][:2]for q in crowd['positions']])
minimum=float(np.linalg.norm(A[:,None]-B[None],axis=-1).min());assert minimum>1.9
assert r['scenicCrowd']['maxGroundingErrorM']<.065
after=phase_probes()
assert prior=={n:h(n) for n in names}
assert before==after,[(frame,a,b)for frame in phases for a,b in zip(before[frame],after[frame])if a!=b][:3]
assert all(len(before[frame])==108 for frame in phases)
# The shape animation is absolute and cyclic. Keep the existing idle assets'
# animation data unchanged. Save at phase one for a repeatable neutral view.
s.frame_set(1)
audit=json.load(open(R/'cc0-animated-visitors/mocap-closed-walk-scene-audit-private.json'))
r.update(mode=mode,walkingVisitor=audit,scenicToWalkerMinimumDistanceM=minimum,unchangedRouteAndRiverObjects=len(names),unchangedProbeCount=sum(map(len,before.values())),phases=list(phases))
(R/f'recovered-quality-{mode}-integration-private.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
out=Path(out);assert out.name.endswith('-trial.blend');bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)

