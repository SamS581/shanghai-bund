"""Retarget recorded CMU 91_02 walking joint trajectories to licensed scan.
Use real measured pose timing/directions with target rest limb lengths,
target scan independent body geometry, and explicit constraint relaxation.
Target scan and mocap performer are unrelated. No biometric matching.
Source contact is a kinematic estimate; target foot drift and strain
are checked, and candidates remain experimental until physical previews.
"""
import json,numpy as np,math,os
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix,diags
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387/assets/hsrd-1438/rig-pilot-1472/idle-skin-1474');m=Path('quality-pilot-387/assets/cmu-mocap-1486');o=p/'cmu-walk-retarget-1487';o.mkdir(exist_ok=True)
D=json.load(open(p/'idle-skin-1474-public.json'));A=np.load(p/'idle-clothed-scan-1474-private.npz');V=A['sourcePositionsLOD1'];F=A['F'];W0=A['weights'];B=A['restJoints'];names=D['bones'];source=json.load(open(p.parent/'body-rig-1473/body-joints-1473-private.json'))[D['poseId']];J={int(k):np.asarray(v['positionM'],'f4')for k,v in source.items()};hip=(J[23]+J[24])*.5;sh=(J[11]+J[12])*.5;lat=J[11]-J[12];lat[2]=0;lat/=np.linalg.norm(lat);up=np.array([0,0,1.]);fwd=np.cross(lat,up);feet=(J[31]-J[29]+J[32]-J[30]);feet[2]=0
if fwd@feet<0:fwd=-fwd
fwd/=np.linalg.norm(fwd)
S=np.load(m/'cmu-walk-1486-private.npz');P=S['positions'].astype('f8');root=S['root'].astype('f8');Sidx={s:i for i,s in enumerate(S['names'])};Mtime=S['time'];T=float(Mtime[-1]);direction=S['direction'];sf=np.array([direction[0],0,direction[1]]);sl=np.array([direction[1],0,-direction[0]]);su=np.array([0,1,0]);js=lambda x:P[:,Sidx[x]]
# Smooth lightly across original 120Hz data, remove only seam residual
# in root-relative trajectories to make a reusable periodic clip.
center=(js('LeftUpLeg')+js('RightUpLeg'))*.5;rel=P-center[:,None,:];rel=gaussian_filter1d(rel,1.4,axis=0);phase=np.linspace(0,1,len(rel))[:,None,None];rel-=phase*(rel[-1]-rel[0]);trajectory=center-center[0];linear=trajectory[-1];speed=float(np.dot(linear,sf)/T)
residual=trajectory-np.linspace(0,1,len(rel))[:,None]*linear;residual=gaussian_filter1d(residual,1.4,axis=0);residual-=np.linspace(0,1,len(rel))[:,None]*(residual[-1]-residual[0]);residual-=residual[0]
def tr(v):return (v@sl)[...,None]*lat+(v@sf)[...,None]*fwd+(v@su)[...,None]*up
Q=tr(rel);rootRes=tr(residual)
def unit(v):return v/max(np.linalg.norm(v),1e-8)
def align(v,u):
 v=unit(v);u=unit(u);cross=np.cross(v,u);sn=np.linalg.norm(cross);co=float(np.clip(v@u,-1,1))
 return Rotation.from_rotvec(cross/max(sn,1e-8)*math.atan2(sn,co)).as_matrix() if sn>1e-8 else np.eye(3)
def rigid(a,b,R):
 M=np.eye(4);M[:3,:3]=R;M[:3,3]=b-R@a;return M
def rot(axis,deg):return Rotation.from_rotvec(axis*math.radians(deg)).as_matrix()
def mapdir(v,src,a):return unit((1-a)*unit(v)+a*unit(src))
def deform(V,W,M):
 X=np.c_[V,np.ones(len(V))];K=np.einsum('ij,jkl->ikl',W,M);return np.einsum('ikl,il->ik',K,X)[:,:3].astype('f4')
edges=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=0),axis=1),axis=0);i,j=edges[:,0],edges[:,1];base=np.linalg.norm(V[i]-V[j],axis=1);valid=base>1e-4
ii=np.r_[i,j];jj=np.r_[j,i];G=coo_matrix((np.ones(len(ii),'f4'),(ii,jj)),shape=(len(V),len(V))).tocsr();G=diags(1/np.maximum(np.asarray(G.sum(1)).ravel(),1))@G;W=W0.copy()
for _ in range(36):
 W=.55*W+.45*(G@W);W/=np.maximum(W.sum(1)[:,None],1e-8)
degree=np.maximum(np.bincount(edges.ravel(),minlength=len(V)),1);movable=~((V[:,2]<.11)|(V[:,2]>1.46));both=(movable[i].astype('f4')+movable[j].astype('f4')).clip(1,2)
def relax(P):
 Q=P.copy()
 for _ in range(36):
  diff=Q[j]-Q[i];length=np.linalg.norm(diff,axis=1);corr=diff*((length-base)/np.maximum(length,1e-8))[:,None];delta=corr/both[:,None]
  D=np.stack([np.bincount(i,weights=delta[:,k],minlength=len(V))-np.bincount(j,weights=delta[:,k],minlength=len(V))for k in range(3)],1)/degree[:,None];Q[movable]=Q[movable]+.72*D[movable]+.025*(P[movable]-Q[movable])
 return Q.astype('f4')
Fmask=[(W[:,i]>.45)&(V[:,2]<.08) for i in (12,15)]
# Source foot/toe orientation varies through natural heel-to-toe gait.
# Use source pitch relative to its reference median, preserve scan shoe
# yaw and geometry; no source finger or noisy thumb motion.
pitch={}
for side in ('Left','Right'):
 ft=Q[:,Sidx[side+'ToeBase']]-Q[:,Sidx[side+'Foot']];pitch[side]=np.arctan2(ft@up,ft@fwd)
 pitch[side]-=np.median(pitch[side])
# For each phase, trajectory and limb directions are from the real clip.
# Target pelvis width and limb lengths remain independent of actor.
def solve(k,a):
 pos=Q[k];Qj=lambda n:pos[Sidx[n]];shift=rootRes[k]*a;M=np.zeros((len(B),4,4));M[0]=rigid(B[0,0],B[0,0]+shift,np.eye(3))
 # Preserve modest captured hip/shoulder rotation without bending the
 # source scan body into motion actor body proportions.
 l=Qj('LeftUpLeg')-Qj('RightUpLeg');l[2]=0
 yaw=math.degrees(math.atan2(l@fwd,l@lat));yaw=np.clip(yaw,-12,12)*a
 l2=Qj('LeftArm')-Qj('RightArm');l2[2]=0
 syaw=math.degrees(math.atan2(l2@fwd,l2@lat));syaw=np.clip(syaw,-15,15)*a
 R=rot(up,-yaw);M[0]=rigid(B[0,0],B[0,0]+shift,R);M[1]=M[0]@rigid(B[1,0],B[1,0],rot(up,-(syaw-yaw)));M[2]=M[1];M[3]=M[2]
 for side,idx in [('Left',4),('Right',7)]:
  b0,b1,b2=B[idx,0],B[idx+1,0],B[idx+2,0];H=(M[1]@np.r_[b0,1])[:3];d1=mapdir(b1-b0,Qj(side+'ForeArm')-Qj(side+'Arm'),a*.75);K=H+np.linalg.norm(b1-b0)*d1;d2=mapdir(b2-b1,Qj(side+'Hand')-Qj(side+'ForeArm'),a*.7);E=K+np.linalg.norm(b2-b1)*d2
  M[idx]=rigid(b0,H,align(b1-b0,K-H));M[idx+1]=rigid(b1,K,align(b2-b1,E-K));M[idx+2]=M[idx+1]
 for side,idx,h,k0,a0 in [('Left',10,23,25,27),('Right',13,24,26,28)]:
  H0,K0,A0=J[h],J[k0],J[a0];H=(M[0]@np.r_[H0,1])[:3];d1=mapdir(K0-H0,Qj(side+'Leg')-Qj(side+'UpLeg'),a);K=H+np.linalg.norm(K0-H0)*d1;d2=mapdir(A0-K0,Qj(side+'Foot')-Qj(side+'Leg'),a);An=K+np.linalg.norm(A0-K0)*d2
  M[idx]=rigid(H0,H,align(K0-H0,K-H));M[idx+1]=rigid(K0,K,align(A0-K0,An-K));M[idx+2]=rigid(A0,An,rot(lat,float(np.clip(math.degrees(pitch[side][k])*a,-28,28))))
 X=deform(V,W,M)
 # Correct constant target floor offset from both actual shoe surfaces.
 # Use moving support shoe's low quantile. This is inferred target
 # contact correction, not measured toe marker or actuation force.
 floor=min(float(np.quantile(X[Fmask[u],2],.025))for u in range(2));X[:,2]-=floor
 return relax(X)
# A true 120Hz recording, select 13 closed phases for compact prototype.
# Do not tune with final visual holdout; multiple blend amplitudes are
# tested numerically, not promoted by speed alone.
candidate=float(os.environ.get('BUND_MOCAP_AMPLITUDE','0.75'));frames=[];rows=[];inds=np.rint(np.linspace(0,len(Mtime)-1,13)).astype('i4')
for k in inds:
 X=solve(k,candidate);frames.append(X);l=np.linalg.norm(X[i]-X[j],axis=1);ratio=l[valid]/base[valid];contact=[]
 for side,mask in enumerate(Fmask):
  contact.append({'side':side,'measuredSourceContact':bool(S['contacts'][k,side]),'targetFootZMin':float(X[mask,2].min()),'targetWorldMeanForwardM':float(np.mean(X[mask]@fwd)+candidate*speed*float(Mtime[k]))})
 rows.append({'timeS':float(Mtime[k]),'p01P99EdgeStretch':np.quantile(ratio,[.01,.99]).tolist(),'edgeFractionStretchOver1p4':float((ratio>1.4).mean()),'minVertexZ':float(X[:,2].min()),'contacts':contact});print('1487',candidate,k,rows[-1]['p01P99EdgeStretch'],flush=True)
closure=float(np.sqrt(np.mean((frames[-1]-frames[0])**2)));drifts=[]
for side in range(2):
 q=[]
 for r in rows[:-1]:
  v=r['contacts'][side]
  if v['measuredSourceContact']:q.append(v['targetWorldMeanForwardM'])
  elif len(q)>=2:drifts.append(max(q)-min(q));q=[]
 if len(q)>=2:drifts.append(max(q)-min(q))
drift=float(max(drifts,default=np.inf));qual=bool(closure<1e-4 and min(r['p01P99EdgeStretch'][0]for r in rows)>.68 and max(r['p01P99EdgeStretch'][1]for r in rows)<1.4 and max(r['edgeFractionStretchOver1p4']for r in rows)<.01 and min(r['minVertexZ']for r in rows)>-.03 and drift<.05)
tag=str(round(candidate*1000));np.savez_compressed(o/f'cmu-retarget-{tag}-1487-private.npz',phasePositions=np.asarray(frames,'f4'),times=Mtime[inds],forward=fwd.astype('f4'),rootVelocityMPerS=candidate*speed)
rep={'poseId':D['poseId'],'sourceMotion':'CMU 91_02 actual motion capture; BVH conversion B Hahne','sourceRootSpeedTargetScaledMPerS':speed,'blendAmplitude':candidate,'candidateRootSpeedMPerS':candidate*speed,'cycleSeconds':T,'sourceLOD1Vertices':len(V),'phaseCount':len(rows),'loopClosureRMSEM':closure,'maxComputedWorldStanceFootDriftM':drift,'qualifiedPrimitiveGaitGeometry':qual,'rows':rows,'limits':'Mocap-derived articulated motion retargeted to unrelated licensed scan. Blend with rest, mesh edge relaxation and floor correction are inferred. Kinematic source contact estimate only. No natural gait quality or actual physical render claim.'};(o/f'cmu-retarget-{tag}-1487-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='rows'},flush=True)
