"""Actual physical clearance of joined regional deck and complete six-region extension,
including intentional overhead canopies. Separate floor test from eye and
forward clearance, avoiding roof falsely counted as floor. No scene save."""
import bpy,numpy as np,json,runpy,collections,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';s=bpy.context.scene
def audit_static(start_region=0,stop_region=6):
 allowed=['2004 original corridor refined upper promenade paving','2004 next corridor corridor refined upper promenade paving','2004 third corridor corridor refined upper promenade paving','2004 fourth corridor corridor refined upper promenade paving','2004 fifth corridor corridor refined upper promenade paving','2004 sixth corridor corridor refined upper promenade paving'];A=[]
 for file in ['original-corridor-refined-deck-private.json','original-corridor-next-refined-deck-private.json']+(['original-corridor-third-refined-deck-private.json','original-corridor-fourth-refined-deck-private.json','original-corridor-fifth-refined-deck-private.json','original-corridor-sixth-refined-deck-private.json'] if True else []):
  D=json.load(open(R/file));A.append(np.asarray(D['vertices']).reshape(-1,31,3))
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checked=ground=eye=forward=0;bad=collections.Counter();ahead=collections.Counter();overhead=collections.Counter();records=[]
 for n,V in enumerate(A):
  if not start_region<=n<stop_region:continue
  print('static probe region',n,'sections',len(V),flush=True)
  for i in range(0,len(V),2):
   d=Vector(V[min(i+3,len(V)-1),15,:]-V[max(i-3,0),15,:]);d.z=0;d.normalize()
   for k in (8,12,16,20,24):
    p=Vector(V[i,k,:]);checked+=1;h,l,n0,ix,obj,M=s.ray_cast(deps,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2)
    ho,lo,no,io,ob,mo=s.ray_cast(deps,p+Vector((0,0,4.0)),Vector((0,0,-1)),distance=1.8)
    if ho:overhead[ob.name]+=1
    if h and obj.name in allowed and abs(l.z-p.z)<.06:
     ground+=1;pos=l+Vector((0,0,1.65));hits=[s.ray_cast(deps,pos,d0,distance=.30)for d0 in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0)))]
     if not any(a[0]for a in hits):eye+=1
     else:
      for a in hits:
       if a[0]:bad[a[4].name]+=1
     f=s.ray_cast(deps,pos,d,distance=1.5)
     if not f[0]:forward+=1
     else:ahead[f[4].name]+=1;records.append(dict(region=n,row=i,cross=k,kind='forward',object=f[4].name,distM=(f[1]-pos).length,world=list(f[1])))
    else:
     name=obj.name if h else 'no hit';bad[name]+=1;records.append(dict(region=n,row=i,cross=k,kind='ground',object=name,world=list(l) if h else list(p)))
 res=dict(mode='integrated',regionIndices=list(range(start_region,stop_region)),checked=checked,exactGround=ground,eyeClear=eye,forwardClear=forward,groundOrEyeBlocking=dict(bad),forwardBlocking=dict(ahead),overheadObjects=dict(overhead),seamM=[float(np.max(np.linalg.norm(a[-1]-b[0],axis=1)))for a,b in zip(A[:-1],A[1:])],failureRecords=records,limits='Actual static ray samples, not runtime walking/pathfinding. Overhead roofs are audited separately from floor and eye clearance.')
 (R/f'original-corridor-six-region-strict-clearance-{start_region}-{stop_region}-private.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items()if k!='failureRecords'},flush=True)

 return res
