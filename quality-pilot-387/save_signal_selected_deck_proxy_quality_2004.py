"""Integrate independently tested visible-deck elevation and source-native physical facade materials.
Validate five phase samples, route/river mesh fingerprints, and all ground probes."""
import bpy,numpy as np,sys,json,runpy,hashlib
from mathutils import Vector
from pathlib import Path
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';mode,features,out=sys.argv[-3:];assert mode in ('day','dusk','night');features=set(features.split(','));assert features<=set(('deckElevation','nativeFacade','palette'))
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
# Test all five reference phases before and after the scenic and material changes.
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
if 'deckElevation' in features:r['visibleDeck']=runpy.run_path(str(root/'build_signal_south_deck_elevation_correction_2004.py'))['build']()
if 'palette' in features and mode=='dusk':r['facadePalette']=runpy.run_path(str(root/'build_signal_proxy_facade_palette_2004.py'))['build']()
if 'nativeFacade' in features and mode in ('dusk','day'):
 strength=.72 if mode=='dusk' else .42
 r['sourceNativeFacade']=runpy.run_path(str(root/'build_signal_proxy_native_uv_material_2004.py'))['build'](mode,strength)
after=phase_probes()
assert prior=={n:h(n) for n in names}
assert all(len(before[f])==len(after[f]) for f in phases)
changedClearance=0
for frame in phases:
 for a,b in zip(before[frame],after[frame]):
  assert a[:4]==b[:4],('hidden floor moved',frame,a,b)
  assert all(q or not p for p,q in zip(a[4],b[4])),('new obstruction',frame,a,b)
  changedClearance+=sum(p!=q for p,q in zip(a[4],b[4]))
r['clearanceImprovedDirections']=changedClearance
assert all(len(before[frame])==108 for frame in phases)
# The shape animation is absolute and cyclic. Keep the existing idle assets'
# animation data unchanged. Save at phase one for a repeatable neutral view.
s.frame_set(1)
r.update(mode=mode,unchangedRouteAndRiverObjects=len(names),unchangedProbeCount=sum(map(len,before.values())),phases=list(phases))
(R/f'selected-deck-proxy-quality-{mode}-integration-private.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
out=Path(out);assert out.name.endswith('-trial.blend');bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)

