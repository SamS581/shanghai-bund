from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
C=np.load(P/'shuttle-cabin-mesh.npz');g=C['group_names'];V=C['vertices'];F=C['triangles'];G=C['group_ids'];M=C['material_ids']
fm=g[G]
geom=json.load(open(P/'cabin-geometry-public.json'))
def priorhall(kind):
 S=np.load(P.parent/'shanghai-118f-fixture-materials-candidate'/f'{kind}-local-module.npz')
 T=S['vertices'][S['triangles']];gn=S['group_names'][S['group_ids']]
 mask=~np.isin(gn,['bounded-cabin','cabin-ceiling-display'])
 if kind=='119f':mask &= ~((gn=='doors') & (np.abs(T[:,:,0]).max(axis=1)<.57))
 return T[mask],gn[mask],int((~mask).sum())
def deformed(openf):
 T=V[F].copy()
 for s in ['landing-door','cabin-door']:
  T[fm==s+'-L',:,0]-=.55*openf;T[fm==s+'-R',:,0]+=.55*openf
 return T
def hit(T,p,d):
 A=T[:,0];E1=T[:,1]-A;E2=T[:,2]-A;d=np.asarray(d,float);d/=np.linalg.norm(d);g=np.cross(d,E2);a=np.einsum('ij,ij->i',E1,g)
 with np.errstate(divide='ignore',invalid='ignore'):
  s=p-A;u=np.einsum('ij,ij->i',s,g)/a;q=np.cross(s,E1);w=np.einsum('ij,j->i',q,d)/a;t=np.einsum('ij,ij->i',E2,q)/a
  ok=(np.abs(a)>1e-9)&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)&(t>1e-5)&np.isfinite(t)
 if not ok.any():return None
 t[~ok]=np.inf;i=np.argmin(t);return int(i),float(t[i])
report={}
for kind in ['b2','119f']:
 T0,gn,ncut=priorhall(kind);Open=np.concatenate([deformed(1),T0]);Closed=np.concatenate([deformed(0),T0]);names=np.r_[fm,gn]
 openr=[];closedr=[]
 for x in np.linspace(-.5,.5,11):
  for y in np.linspace(.10,2.10,11):
   a=hit(Open,[x,y,1.5],[0,0,-1]);b=hit(Closed,[x,y,1.5],[0,0,-1])
   openr.append(a is not None and a[1]>3.5 and names[a[0]] in ['interior-panel','outer-wall-backing','handrail'])
   closedr.append(b is not None and names[b[0]].startswith('landing-door') and b[1]<1.64)
 assert all(openr),(kind,'open blocked',sum(openr))
 assert all(closedr),(kind,'closed leak',sum(closedr))
 floor=[]
 for z in np.linspace(-1.6,3,185):
  for x in [-.22,0,.22]:
   a=hit(Open,[x,1.62,z],[0,-1,0]);floor.append(a is not None and abs(a[1]-1.62)<.004)
 assert all(floor),(kind,sum(floor))
 report[kind]={'oldRemovedTriangles':ncut,'openApertureRayChecks':len(openr),'openAllPass':True,'closedDoorRayChecks':len(closedr),'closedAllPass':True,'pathSupportSamples':len(floor),'pathFloorAllWithin4mm':True}
# Check door collision in all visual frames with conservative visitor capsule:
# body radius .26, height1.78, all doors slide across x and y, bounded z slab.
animations={}
for file in P.glob('*-animation.npz'):
 a=np.load(file);p=a['camera'];r=.26;door=a['doorOpenFraction'];z=p[:,2];x=p[:,0]
 collision=[];cross_count=0;minGap=10.
 for k in range(len(z)):
  for layer,zz,thick in [('landing',-.064,.025),('cabin',-.167,.032)]:
   if abs(z[k]-zz)<=r+thick/2:
    cross_count+=1;gap=.55*door[k]-abs(x[k])-r;minGap=min(minGap,float(gap));collision.append(gap>=.0)
  if z[k]<-.30:
   assert z[k]-r>=geom['rearPlaneZ'] and abs(x[k])+r<=geom['clearWidthM']/2-.05
 assert all(collision)
 switch=np.flatnonzero(np.diff(a['localHallContext'])!=0)+1
 assert np.all(door[switch]==0)
 animations[file.stem]={'frames':len(z),'doorZoneCapsuleChecks':cross_count,'allDoorMotionClear':True,'minSideClearanceMWhileCrossing':minGap,'contextSwitchWhileDoorsClosed':True,'contextSwitchCount':len(switch),'finiteCameraAndForward':bool(np.isfinite(p).all() and np.isfinite(a['forward']).all())}
(P/'cabin-audit-public.json').write_text(json.dumps({'combinedLocalHallChecks':report,'animationChecks':animations,'limits':'Analytical visual geometry validation, not real elevator certification, operational logic or as-built access.'},indent=2));print(json.dumps({'hall':report,'animations':animations},indent=2))
