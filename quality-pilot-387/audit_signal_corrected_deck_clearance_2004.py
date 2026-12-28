"""Actual before/after physical corrected deck route audit across five phases.
The hidden path mesh and route station coordinates must remain identical."""
import bpy,numpy as np,json,runpy,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';J=R.parent;D=json.load(open(R/'visible-deck-eye-feet-audit-private.json'));C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];s=bpy.context.scene;W=lambda x:Vector((x[0],-x[2],x[1]));target='1792 connected graded photographic-pattern stone deck';hidden=bpy.data.objects['1656 upper path scoped to fitted landward edge']
def hashmesh(o):return hashlib.sha256(np.asarray([tuple(o.matrix_world@v.co)for v in o.data.vertices],dtype='<f4').tobytes()+np.asarray([k for f in o.data.polygons for k in f.vertices],dtype='<i4').tobytes()).hexdigest()
priorHash=hashmesh(hidden)
def audit():
 out=[]
 for phase in (1,85,169,253,338):
  s.frame_set(phase);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
  for q in D['eyes']:
   i=q['row'];p=W(C[i]);t=W(C[min(i+1,88)])-W(C[max(i-1,44)]);t.z=0;t.normalize();lat=Vector((-t.y,t.x,0));xy=p+lat*q['offset'];loc=xy+Vector((0,0,3.));g=None
   for _ in range(60):
    ok,l,n,idx,o,m=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=15)
    if not ok:break
    if n.z>.55 and o.name==target:g=l;break
    loc=l+Vector((0,0,-.015))
   assert g is not None,(phase,i,q['offset'])
   eye=g+Vector((0,0,1.65));clear=all(not s.ray_cast(deps,eye,d,distance=.30)[0]for d in (t,-t,lat,-lat));out.append(dict(phase=phase,row=i,offset=q['offset'],visibleZ=float(g.z),clear=clear))
 return out
prior=audit();build=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_south_deck_elevation_correction_2004.py'))['build']();after=audit();assert priorHash==hashmesh(hidden);assert len(prior)==len(after)==150;assert all(a['clear'] or not p['clear'] for p,a in zip(prior,after)),('new eye-height obstruction',sum(a['clear'] for a in after));assert all(p['row']==a['row'] and p['offset']==a['offset'] for p,a in zip(prior,after))
o=dict(probes=len(after),priorClear=sum(p['clear']for p in prior),candidateClear=sum(a['clear']for a in after),medianEyeHeightShiftM=float(np.median([a['visibleZ']-p['visibleZ']for p,a in zip(prior,after)])),hiddenGeometryUnchanged=True,build=build)
(R/'corrected-deck-clearance-audit-private.json').write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2),flush=True)
