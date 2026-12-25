"""Derive conservative preliminary physical scene walking envelope from
actual cap/stone curb and western retaining border on the selected mesh.
This is not a final collision system; it explicitly replaces reliance on the
old constant lateral width for future interactive delivery."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';m=json.load(open('release382/Full-scene/scene-manifest.json'));route=np.asarray(m['splat']['routePointsM']);route=route[np.argsort(route[:,2])]
def verts(roots):
 a=[]
 for o in bpy.data.objects:
  if o.type=='MESH' and not o.hide_render and o.name.startswith(roots):
   q=np.asarray([o.matrix_world@v.co for v in o.data.vertices]);a.append(q[:,[0,1]]*np.array([1,-1]))
 return np.concatenate(a)
east=verts(('solid continuous rail cap','continuous photo-guided stone river rail curb','493 measured pier','493 lamp anchored inferred pier','measured granite pier'))
west=verts(('continuous measured-profile western retaining and planting ston',))
def boundary(A,z,side):
 sel=np.abs(A[:,1]-z)<.65
 if not sel.any():sel=np.abs(A[:,1]-z)<1.35
 if not sel.any():return None
 return float(np.min(A[sel,0]) if side=='east' else np.max(A[sel,0]))
zs=np.arange(route[0,2],route[-1,2]+.001,.25);rows=[]
for z in zs:
 x=float(np.interp(z,route[:,2],route[:,0]));E=boundary(east,z,'east');W=boundary(west,z,'west')
 # .35 m physical margin to curb/stone, not a measured body width.
 if E is None or W is None:continue
 lo=max(-3.2,W+.35-x);hi=min(3.2,E-.35-x)
 rows.append([float(z),x,float(lo),float(hi)])
a=np.asarray(rows);width=a[:,3]-a[:,2];r={'sampleSpacingM':.25,'samples':len(rows),'nominalPreviousHalfWidthM':3.2,'minimumConservativeWidthM':float(width.min()),'medianConservativeWidthM':float(np.median(width)),'minimumEastOffsetM':float(a[:,3].min()),'minimumWestOffsetMagnitudeM':float((-a[:,2]).min()),'tightenedEasternSamples':int(np.sum(a[:,3]<3.199)),'tightenedWesternSamples':int(np.sum(a[:,2]>-3.199)),'invalidSamples':int(np.sum(width<=0)),'limits':'Preliminary horizontal-X envelope; exact collision and lateral direction still require actual interactive engine tests. Outside measured geometry is not inferred walkable.'}
(p/'physical-walk-envelope-500.json').write_text(json.dumps({'summary':r,'columns':['routeZ','routeCenterX','minLateralX','maxLateralX'],'samples':rows},indent=2));(p/'physical-walk-envelope-500-report.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
