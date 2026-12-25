"""Candidate smooth, source-supported lateral correction to shared physical
rail, curb, seawall, adjoining paving. Preserves lamp anchor and prior direct
crest measurements. Never selects automatically; actual QA required."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';D=np.load(p/'rail-crest-549-private.npz');z=D['z'];x=D['baseX'];d=D['offset'];ok=D['trainSupport']
env=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);m=json.load(open('release382/Full-scene/scene-manifest.json'))['railDetail'];measured=[m['rangeZ']]+[q['rangeZ'] for q in m['segments']]+[[91.23,98.75]]
grid=np.arange(z.min(),z.max(),.10);dx=np.interp(grid,z,d);support=np.interp(grid,z,ok.astype(float))
# Only alter in the neighborhoods of corroborated actual train samples.
# Smooth support over ~0.6m; no large unobserved extrapolation.
ker=np.array([1,2,3,4,3,2,1],float);ker/=ker.sum();support=np.convolve(support,ker,'same');w=np.clip(support/.6,0,1);w=w*w*(3-2*w);dx*=w
for lo,hi in measured:
 a=np.maximum(np.maximum(lo-grid,grid-hi),0);a=np.clip(a/.8,0,1);dx*=a*a*(3-2*a)
lamps=-np.array([q['lightPosition'][1] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']]);near=np.min(abs(grid[:,None]-lamps[None,:]),axis=1);w=np.clip((near-.65)/.75,0,1);dx*=w*w*(3-2*w)
ref=np.interp(grid,z,x);bound=np.interp(grid,env[:,0],env[:,1]+env[:,3])+.30;dx=np.maximum(dx,np.minimum(0,bound-ref));dx=np.clip(dx,-.9,.9)
dx=np.convolve(dx,np.array([1,2,3,2,1])/9.,'same')
# Re-apply hard anchor and clearance constraint after smoothing.
dx[near<.65]=0
for lo,hi in measured:dx[(grid>=lo)&(grid<=hi)]=0
dx=np.maximum(dx,np.minimum(0,bound-ref))
def world(o):return np.array([o.matrix_world@v.co for v in o.data.vertices])
warped=[]
for o in bpy.data.objects:
 if o.type!='MESH':continue
 rail=o.name.startswith(('solid continuous rail cap','steel tension wire','leaning steel post','continuous photo-guided stone river rail curb','continuous physical seawall'))
 pav=o.name.startswith('photographic paving band')
 if not (rail or pav):continue
 v=world(o);zz=-v[:,1];dr=np.interp(zz,grid,dx,left=0,right=0)
 if pav:
  rr=np.interp(zz,grid,ref);w=np.clip((v[:,0]-(rr-2.8))/2.8,0,1);dr*=w*w*(3-2*w)
 sel=abs(dr)>.002
 if not sel.any():continue
 if o.data.users>1:o.data=o.data.copy()
 inv=o.matrix_world.inverted();v[sel,0]+=dr[sel]
 for i in np.flatnonzero(sel):o.data.vertices[int(i)].co=inv@Vector(v[i])
 o.data.update();warped.append(o.name)
rep={'candidateWarpedMeshes':len(warped),'changedLengthM':float((abs(dx)>.035).sum()*.1),'peakDeltaM':float(abs(dx).max()),'medianDeltaM':float(np.median(abs(dx[abs(dx)>.035]))) if (abs(dx)>.035).any() else 0.,'preservedMeasuredIntervals':len(measured),'lockedLampCount':len(lamps),'limits':'Candidate only; lateral warp, existing height/profile. Preliminary local clearance bound, actual separate verification needed.'}
(p/'rail-crest-552-scene-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-552-rail-candidate.blend'))
