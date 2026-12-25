"""Candidate physical shoreline style completion: use measured northern lamp
anchors and training-derived alternating bay profile where crest geometry is
not directly measured. Retain every previously validated measured segment,
taper transitions, do not extrapolate missing southern lamp data."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';prof=json.load(open(p/'rail-bay-497-profile.json'))['profile'];m=json.load(open('release382/Full-scene/scene-manifest.json'));r=m['railDetail'];measured=[r['rangeZ']]+[q['rangeZ'] for q in r['segments']]+[[91.23,98.75]]
def world(o):return np.array([o.matrix_world@v.co for v in o.data.vertices])
cap=bpy.data.objects['solid continuous rail cap'];A=world(cap);Z=-A[:,1];grid=np.arange(Z.min(),Z.max()+.01,.10);xs=[];zs=[]
for z0 in grid:
 v=A[np.abs(Z-z0)<.12]
 if len(v):top=v[v[:,2]>v[:,2].max()-.02];zs.append(z0);xs.append(top[:,0].mean())
zs=np.asarray(zs);xs=np.asarray(xs)
lamps=sorted([[float(world(o)[:,0].mean()),float(-world(o)[:,1].mean())] for o in bpy.data.objects if o.name.startswith('lamp pole')],key=lambda v:v[1]);L=np.array(lamps);print('anchors',len(L),flush=True)
tgt=np.interp(zs,zs,xs);valid=np.zeros(len(zs),'f4');intervals=[]
for i,(a,b) in enumerate(zip(L[:-1],L[1:])):
 if not 14<=i<=40 or not 7.5<b[1]-a[1]<12.5:continue
 T=(zs-a[1])/(b[1]-a[1]);s=(T>=0)&(T<=1);q=np.asarray(prof[str(i%2)]['samples']);x=a[0]+(b[0]-a[0])*T[s]+np.interp(T[s],q[:,0],q[:,1]);tgt[s]=x;valid[s]=1;intervals.append([i,float(a[1]),float(b[1]),'convex' if i%2 else 'straight'])
# Never modify directly measured geometry. Taper within adjacent inferred zone.
for lo,hi in measured:
 d=np.maximum(np.maximum(lo-zs,zs-hi),0);w=np.clip(d/1.4,0,1);w=w*w*(3-2*w);valid*=w
# Fade endpoints and unsupported gap boundaries for continuity.
valid*=np.clip((zs-L[14,1])/1.3,0,1)*np.clip((L[41,1]-zs)/1.3,0,1)
for i,(a,b) in enumerate(zip(L[:-1],L[1:])):
 if 14<=i<=40 and not 7.5<b[1]-a[1]<12.5:
  d=np.maximum(np.maximum(a[1]-zs,zs-b[1]),0);w=np.clip(d/1.3,0,1);valid*=w*w*(3-2*w)
delta=np.clip(tgt-xs,-1.8,1.8)*valid
warped=[]
for o in bpy.data.objects:
 if o.type!='MESH':continue
 near=o.name.startswith(('solid continuous rail cap','steel tension wire','leaning steel post','continuous photo-guided stone river rail curb','continuous physical seawall'))
 pav=o.name.startswith('photographic paving band')
 if not (near or pav):continue
 coords=world(o);z=-coords[:,1];dx=np.interp(z,zs,delta,left=0,right=0)
 if pav:
  ref=np.interp(z,zs,xs);w=np.clip((coords[:,0]-(ref-2.8))/2.8,0,1);w=w*w*(3-2*w);dx*=w
 sel=np.abs(dx)>.001
 if not sel.any():continue
 if o.data.users>1:o.data=o.data.copy()
 inv=o.matrix_world.inverted();coords[sel,0]+=dx[sel]
 for i in np.flatnonzero(sel):o.data.vertices[int(i)].co=inv@Vector(coords[i])
 o.data.update();warped.append(o.name)
rep={'inferredIntervals':intervals,'eligibleLengthM':sum(x[2]-x[1] for x in intervals),'changedLengthM':float(np.sum(np.abs(delta)>.035)*.1),'peakDisplacementM':float(np.max(np.abs(delta))),'medianChangedDisplacementM':float(np.median(np.abs(delta[np.abs(delta)>.035]))),'modifiedMeshes':len(warped),'preservedMeasuredZ':measured,'limits':'Repeated style profile anchored to measured lamps, not individual survey. Global southern missing anchors are unchanged. Exact physical geometry remains to be verified against independent photos.'}
(p/'rail-bay-497-scene-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-497-repeated-rail-candidate.blend'))
