"""Prototype slow promenade gait on the independently qualified licensed
scan rig. Exact measured rest bone lengths, inferred walking motion via
two-bone IK and contact-constrained relative foot trajectory. In-place
body plus explicit root speed for later route simulation. Validate stance
contact, leg lengths, mesh edge stretch and floor; reject if unstable.
No actual person motion, motion capture or visually verified gait claim.
"""
import json,numpy as np,math
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix,diags
p=Path('quality-pilot-387/assets/hsrd-1438/rig-pilot-1472/idle-skin-1474');o=p/'walk-ik-1484';o.mkdir(exist_ok=True);D=json.load(open(p/'idle-skin-1474-public.json'));assert D['qualifiedPrimitiveDeformation'];A=np.load(p/'idle-clothed-scan-1474-private.npz');V=A['sourcePositionsLOD1'];F=A['F'];W=A['weights'];V0=A['sourcePositionsLOD2'];W0=A['weightsLOD2'];B=A['restJoints'];parent=A['parent'];names=D['bones'];source=json.load(open(p.parent/'body-rig-1473/body-joints-1473-private.json'))[D['poseId']];J={int(k):np.asarray(v['positionM'],'f4')for k,v in source.items()};hip=(J[23]+J[24])*.5;sh=(J[11]+J[12])*.5;lat=J[11]-J[12];lat[2]=0;lat/=np.linalg.norm(lat);up=np.array([0,0,1.]);fwd=np.cross(lat,up);feet=(J[31]-J[29]+J[32]-J[30]);feet[2]=0
if fwd@feet<0:fwd=-fwd
fwd/=np.linalg.norm(fwd);T=1.1;stance=.61;stride=.44;velocity=stride/(stance*T);swingLift=.06;steps=12
def rotate(axis,degrees):return Rotation.from_rotvec(np.asarray(axis)*math.radians(degrees)).as_matrix()
def rigid(a,b,R):
 M=np.eye(4);M[:3,:3]=R;M[:3,3]=b-R@a;return M
def align(v,u):
 v=v/max(np.linalg.norm(v),1e-8);u=u/max(np.linalg.norm(u),1e-8);cross=np.cross(v,u);sin=np.linalg.norm(cross);cos=float(np.clip(v@u,-1,1))
 return Rotation.from_rotvec(cross/max(sin,1e-8)*math.atan2(sin,cos)).as_matrix()if sin>1e-8 else np.eye(3)
def foot(phase,rest):
 p=phase%1.;lat0=(rest-hip)@lat
 if p<stance:
  f=stride*.5-stride*p/stance;h=0.;ground=True
 else:
  u=(p-stance)/(1-stance);swingT=(1-stance)*T;v0=-velocity*swingT
  f=(2*u**3-3*u**2+1)*(-stride/2)+(u**3-2*u*u+u)*v0+(-2*u**3+3*u*u)*(stride/2)+(u**3-u*u)*v0;h=swingLift*math.sin(math.pi*u)**2;ground=False
 a=hip+lat0*lat+(f+.55*(rest-hip)@fwd)*fwd;a[2]=rest[2]+h;return a,ground
def knee(H,K,A,H0,K0,A0):
 a=float(np.linalg.norm(K0-H0));b=float(np.linalg.norm(A0-K0));v=A-H;L=float(np.linalg.norm(v));assert abs(a-b)+1e-4<L<a+b-.0005,(a,b,L)
 direction=v/L;x=(a*a-b*b+L*L)/(2*L);y=math.sqrt(max(0,a*a-x*x));old=A0-H0;old/=np.linalg.norm(old);bend=K0-H0-old*((K0-H0)@old);bend-=direction*(bend@direction)
 if np.linalg.norm(bend)<.015:bend=fwd-direction*(fwd@direction)
 bend/=np.linalg.norm(bend);return H+direction*x+bend*y
def transform(t):
 phase=(t/T)%1.;s=math.sin(2*math.pi*phase);rootShift=lat*.018*s+up*(.022-.012*math.cos(4*math.pi*phase));legs=[];contact=[]
 for side,idx,h,k,a in [('left',10,23,25,27),('right',13,24,26,28)]:
  off=0. if side=='left'else .5;Anew,st=foot(phase+off,J[a]);H0=J[h];K0=J[k];A0=J[a];length=np.linalg.norm(K0-H0)+np.linalg.norm(A0-K0);Hnew=H0+rootShift
  # Lower root if needed to retain exact two-bone reachable ankle.
  hor=np.linalg.norm((Anew-Hnew)[:2]);maxVertical=math.sqrt(max(.001,(length-.012)**2-hor*hor));maxH=Anew[2]+maxVertical
  if Hnew[2]>maxH:rootShift[2]-=Hnew[2]-maxH
  legs.append((side,idx,H0,K0,A0,Anew,st))
 M=np.zeros((len(B),4,4));M[0]=rigid(B[0,0],B[0,0]+rootShift,np.eye(3));R=rotate(up,2.0*s)@rotate(fwd,1.1*s);M[1]=M[0]@rigid(B[1,0],B[1,0],R);M[2]=M[1]@rigid(B[2,0],B[2,0],rotate(up,-1.2*s));M[3]=M[2]
 for side,idx,sgn in [('left',4,1),('right',7,-1)]:
  M[idx]=M[1]@rigid(B[idx,0],B[idx,0],rotate(lat,sgn*10*s));M[idx+1]=M[idx]@rigid(B[idx+1,0],B[idx+1,0],rotate(lat,sgn*3*s));M[idx+2]=M[idx+1]
 for side,idx,H0,K0,A0,Anew,st in legs:
  Hnew=H0+rootShift;Knew=knee(Hnew,K0,Anew,H0,K0,A0);M[idx]=rigid(H0,Hnew,align(K0-H0,Knew-Hnew));M[idx+1]=rigid(K0,Knew,align(A0-K0,Anew-Knew));M[idx+2]=rigid(A0,Anew,np.eye(3));contact.append({'side':side,'stance':st,'anklePositionM':Anew.tolist(),'actualUpperBoneLengthM':float(np.linalg.norm(Knew-Hnew)),'actualLowerBoneLengthM':float(np.linalg.norm(Anew-Knew))})
 return M,rootShift,contact
def deform(V,W,M):
 P=np.c_[V,np.ones(len(V))];T0=np.einsum('ij,jkl->ikl',W,M);return np.einsum('ikl,il->ik',T0,P)[:,:3].astype('f4')
# High-detail edge statistics; use all edges directly from original LOD1.
edges=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=0),axis=1),axis=0);base=np.linalg.norm(V[edges[:,0]]-V[edges[:,1]],axis=1);ok=base>1e-4;rows=[];frames=[];footMasks={}
# Smooth only skin influence, never original scan vertices; high-resolution
# adjacency retains actual connected garment and avoids adjacent-limb leakage.
ii=np.r_[edges[:,0],edges[:,1]];jj=np.r_[edges[:,1],edges[:,0]]
G=coo_matrix((np.ones(len(ii),'f4'),(ii,jj)),shape=(len(V),len(V))).tocsr();G=diags(1/np.maximum(np.asarray(G.sum(1)).ravel(),1))@G
for _ in range(36):
 W=.55*W+.45*(G@W);W/=np.maximum(W.sum(1)[:,None],1e-8)

for side,idx in [('left',12),('right',15)]:
 footMasks[side]=(W[:,idx]>.45)&(V[:,2]<.08)
# Rest-length edge projection with a soft pose tether. Preserve head
# and floor contact vertices; never change source topology or UV.
# This is a numerical stabilizer rather than a measured soft-tissue model.
degree=np.maximum(np.bincount(edges.ravel(),minlength=len(V)),1)
movable=~((V[:,2]<.11)|(V[:,2]>1.46))
def relax(P):
 Q=P.copy();i,j=edges[:,0],edges[:,1]
 for _ in range(36):
  diff=Q[j]-Q[i];length=np.linalg.norm(diff,axis=1)
  corr=diff*((length-base)/np.maximum(length,1e-8))[:,None]
  both=(movable[i].astype('f4')+movable[j].astype('f4')).clip(1,2)
  delta=corr/both[:,None]
  D=np.stack([np.bincount(i,weights=delta[:,k],minlength=len(V))-np.bincount(j,weights=delta[:,k],minlength=len(V))for k in range(3)],1)/degree[:,None]
  Q[movable]=(Q[movable]+.72*D[movable]+.025*(P[movable]-Q[movable]))
 return Q.astype('f4')
for t in np.linspace(0,T,steps+1):
 M,shift,contacts=transform(float(t));P=relax(deform(V,W,M));frames.append(P);new=np.linalg.norm(P[edges[:,0]]-P[edges[:,1]],axis=1);ratio=new[ok]/base[ok];f0=[]
 for q in contacts:
  mask=footMasks[q['side']];z=P[mask,2];v=V[mask,2];f0.append({'side':q['side'],'stance':q['stance'],'footVertexCount':int(mask.sum()),'medianFootVerticalShiftM':float(np.median(z-v))if len(z)else None,'minFootGroundHeightM':float(z.min())if len(z)else None,'footWorldForwardMeanM':float(np.mean(P[mask]@fwd)+velocity*t)if len(z)else None,**{k:q[k]for k in ('actualUpperBoneLengthM','actualLowerBoneLengthM')}})
 rows.append({'timeS':float(t),'p01P99EdgeStretch':np.quantile(ratio,[.01,.99]).tolist(),'edgeFractionStretchOver1p4':float((ratio>1.4).mean()),'edgeFractionCompressUnder0p6':float((ratio<.6).mean()),'minVertexZ':float(P[:,2].min()),'rootShiftM':shift.tolist(),'contacts':f0});print('1484 gait sample',round(t,2),rows[-1]['p01P99EdgeStretch'],rows[-1]['minVertexZ'],flush=True)
closure=float(np.sqrt(np.mean((frames[-1]-frames[0])**2)));drifts=[]
for side in ('left','right'):
 a=[(r['timeS'],next(q for q in r['contacts']if q['side']==side))for r in rows[:-1]];start=[]
 for t,q in a:
  if q['stance']:start.append(q['footWorldForwardMeanM'])
  elif len(start)>=2:drifts.append(max(start)-min(start));start=[]
 if len(start)>=2:drifts.append(max(start)-min(start))
maxDrift=float(max(drifts,default=np.inf));qual=bool(closure<1e-5 and min(q['p01P99EdgeStretch'][0]for q in rows)>.68 and max(q['p01P99EdgeStretch'][1]for q in rows)<1.40 and max(q['edgeFractionStretchOver1p4']for q in rows)<.01 and min(q['minVertexZ']for q in rows)>-.025 and maxDrift<.03)
np.savez_compressed(o/'walk-ik-1484-private.npz',phasePositions=np.asarray(frames,'f4'),times=np.linspace(0,T,steps+1,dtype='f4'),forward=fwd.astype('f4'),rootVelocityMPerS=velocity)
rep={'poseId':D['poseId'],'inferredStrideM':stride,'cycleSeconds':T,'inferredRootVelocityMPerS':velocity,'stanceFraction':stance,'highDetailAdjacencySkinSmoothingIterations':36,'restLengthRelaxationIterations':36,'sourceLOD1Vertices':len(V),'phaseCount':len(rows),'loopClosureRMSErrorM':closure,'maxComputedWorldStanceFootDriftM':maxDrift,'qualifiedPrimitiveGaitGeometry':qual,'rows':rows,'limits':'Inferred IK promenade gait on licensed static scan geometry, no actual captured person motion, real walking speed or animation quality claim. Contact and edge checks are numerical only; actual physical renders and gait visual quality required. If failed, reject before integration.'};(o/'walk-ik-1484-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='rows'},flush=True)
