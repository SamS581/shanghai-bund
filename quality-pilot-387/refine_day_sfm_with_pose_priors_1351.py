"""Metric prior-constrained bundle adjustment after unconstrained COLMAP
collapsed a rotation-heavy station network. Provider GPS similarity,
previous physical landmark controls, feature tracks and fixed radial camera
intrinsics; third lamp and selected track observations withheld. No new
appearance-reserve cameras/images used. Reject rather than publish a bad
geographic alignment."""
import json,numpy as np,pycolmap as C
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349')
Q=json.load(open('quality-pilot-387/day-train-pose-1140/source-poses-1140-private.json'));S={r['name']:r for r in json.load(open(p/'input-1349-private.json'))};M=json.load(open(p.parent/'metadata-1342-private.json'));D={q['id']:q for row in M['cells'] for q in row['data']};rel=json.load(open(p/'aligned-poses-0-1350-private.json'))['poses'];R=C.Reconstruction(p/'models/0');ims=sorted([x for x in R.images.values() if x.has_pose],key=lambda x:x.name);n=len(ims);assert n==17;imap={im.image_id:i for i,im in enumerate(ims)}
G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open('quality-pilot-387/physical-walk-envelope-500.json'))['samples'])
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3.-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
geo=np.array([D[S[im.name]['id']]['computed_geometry']['coordinates'] for im in ims]);X=(geo-geo.mean(0))*np.array([95100.,-111100.]);idx=[i for i,im in enumerate(ims) if S[im.name]['oldIndex'] is not None];Y=np.array([Q[str(S[ims[i].name]['oldIndex'])]['C'] for i in idx])[:,[0,2]];x=X[idx]-X[idx].mean(0);y=Y-Y.mean(0);U,s,V=np.linalg.svd(x.T@y);A=U@np.diag([1.,np.linalg.det(U@V)])@V;scale=np.sum((x@A)*y)/np.sum(x*x);T=Y.mean(0)-scale*X[idx].mean(0)@A;loc=scale*X@A+T
Cs=np.zeros((n,3));Rs=[];K=[]
for i,im in enumerate(ims):
 q=S[im.name];old=q['oldIndex'];c=np.array([loc[i,0],gy(*loc[i])+1.5,loc[i,1]])
 if old is not None:c=np.asarray(Q[str(old)]['C']);rot=np.asarray(Q[str(old)]['R'])
 else:rot=np.asarray(rel[im.name]['R'])
 Cs[i]=c;Rs.append(rot);K.append(list(R.cameras[im.camera_id].params))
Rs=np.array(Rs);K=np.array(K)
def rays(i,uv):
 f,px,py,k1,k2=K[i];u=(uv-[px,py])/f;q=u.copy()
 for _ in range(5):
  r2=(q*q).sum(-1);q=u/(1+k1*r2+k2*r2*r2)
 a=np.r_[q,1.]@Rs[i];return a/np.linalg.norm(a)
def project(P,C0,R0,K0):
 a=np.einsum('...ij,...j->...i',R0,P-C0);z=a[...,2];uv=a[...,:2]/np.maximum(z[...,None],.05);r2=(uv*uv).sum(-1);f,px,py,k1,k2=np.moveaxis(K0,-1,0);fac=1+k1*r2+k2*r2*r2
 return uv*fac[...,None]*f[...,None]+np.stack([px,py],-1),z
rng=np.random.default_rng(1351);points=[];colors=[];Uobs=[];Iobs=[];Jobs=[];train=[];ids=[];nCross=0
for id,pt in R.points3D.items():
 obs=[]
 for e in pt.track.elements:
  i=imap[e.image_id];uv=np.asarray(ims[i].points2D[e.point2D_idx].xy);obs.append((i,uv,rays(i,uv)))
 if len(obs)<3:continue
 I=np.array([e[0] for e in obs]);V=np.array([e[1] for e in obs]);D0=np.array([e[2] for e in obs]);A0=Cs[I];base=np.linalg.norm(A0[:,None,:]-A0[None,:,:],axis=-1)
 if base.max()<2.5:continue
 # Initial points from maximally separated source camera pairs. Require
 # positive depth and plausible agreement across 3 independent observations.
 trials=[]
 for a in range(len(I)):
  for b in range(a+1,len(I)):
   if base[a,b]<2.5:continue
   u,v=D0[a],D0[b];ab=u@v;den=1-ab*ab
   if den<1e-7:continue
   d=A0[b]-A0[a];t=(u@d-ab*(v@d))/den;w=(ab*(u@d)-v@d)/den
   if min(t,w)<1. or max(t,w)>2500:continue
   P=(A0[a]+t*u+A0[b]+w*v)/2;pp,z=project(P,A0,Rs[I],K[I]);err=np.linalg.norm(pp-V,axis=1);good=(err<35)&(z>0)
   if good.sum()>=3:trials.append((int(good.sum()),-float(np.median(err[good])),P,good))
 if not trials:continue
 _,__,P,good=max(trials,key=lambda x:(x[0],x[1]));I=I[good];V=V[good];A0=Cs[I]
 if np.linalg.norm(A0[:,None,:]-A0[None,:,:],axis=-1).max()<2.5:continue
 j=len(points);points.append(P);colors.append(pt.color);ids.append(int(id));nCross+=1
 # Reserve a feature observation only if the remaining train observations
 # retain metric baseline and at least three observations, not a full image.
 keep=np.ones(len(I),bool)
 if len(I)>=4:
  for k in rng.permutation(len(I)):
   ia=np.delete(I,k);X0=Cs[ia]
   if np.linalg.norm(X0[:,None,:]-X0[None,:,:],axis=-1).max()>2.5:keep[k]=False;break
 Uobs.extend(V);Iobs.extend(I);Jobs.extend([j]*len(I));train.extend(keep)
P0=np.asarray(points);colors=np.asarray(colors);Uobs=np.asarray(Uobs);Iobs=np.asarray(Iobs);Jobs=np.asarray(Jobs);train=np.asarray(train);assert len(P0)>=20,(len(P0),nCross);print('initial metric cross-station tracks',len(P0),'observations',len(Uobs),'reserved',int((~train).sum()),flush=True)
# Absolute geometry controls previously applied to OLD train cameras only.
L={q['name']:q for q in json.load(open('quality-pilot-387/rail-lamp-anchors-497.json'))};H={q['lampAnchor']:q['height'] for q in json.load(open('quality-pilot-387/lamp-pier-493-scene-report.json'))['supportSizes']};P=[];B=[]
for k in range(6,9):
 key=f'lamp pole.{k:03d}';a,b=np.asarray(L[key]['lo']),np.asarray(L[key]['hi']);P.append([(a[0]+b[0])/2,b[2]+.35,-(a[1]+b[1])/2]);B.append([P[-1][0],a[2]+H[key],P[-1][2]])
uv={0:[[486.6,147.5],[357.4,172.6],[307,181.8]],1:[[401.4,157],[302.4,173.6],[258.5,182.0]],2:[[369,156],[278.,172.2],[233.3,180]],3:[[310.8,135],[213.5,172.2],[182.5,182]],4:[[336.5,131.2],[236,173.5],[200.,184]],5:[[401.5,127.6],[281.6,179.3],[251.2,192.8]]};caps={0:[490.8,202.7],1:[403.3,203],2:[371.4,200],3:[312.7,218.4],4:[339.5,220],5:[408.4,231.5]};mag={0:[330,157.4],1:[280.3,158.9],2:[257,156.8],3:[265.1,168.6],4:[287.9,168.4],5:[337,175.5]}
ci=[];cp=[];cu=[];vi=[];vp=[];vu=[]
for i in idx:
 k=S[ims[i].name]['oldIndex'];ci.extend([i]*4);cp.extend([P[0],P[1],B[0],[711.3,316.6,-1289.3]]);cu.extend([uv[k][0],uv[k][1],caps[k],mag[k]]);vi.append(i);vp.append(P[2]);vu.append(uv[k][2])
ci=np.asarray(ci);cp=np.asarray(cp);cu=np.asarray(cu)*2016/512;vi=np.asarray(vi);vp=np.asarray(vp);vu=np.asarray(vu)*2016/512
ii=Iobs[train];jj=Jobs[train];vv=Uobs[train];m=len(P0)
sigmaC=np.array([.55 if i in idx else .95 for i in range(n)]);sigmaR=np.deg2rad([1.2 if i in idx else 2.2 for i in range(n)])
def decode(a):
 cam=a[:n*6].reshape(n,6);return Cs+cam[:,:3],Rotation.from_rotvec(cam[:,3:]).as_matrix()@Rs,a[n*6:].reshape(m,3)
def cost(a):
 c,r,X=decode(a);up,z=project(X[jj],c[ii],r[ii],K[ii]);uq,zq=project(cp,c[ci],r[ci],K[ci]);cam=a[:n*6].reshape(n,6)
 return np.r_[(up-vv).ravel()/3.5,np.maximum(0,.5-z)*3.,(uq-cu).ravel()/8.,(cam[:,:3]/sigmaC[:,None]).ravel(),(cam[:,3:]/sigmaR[:,None]).ravel()]
# Sparse dependency graph reduces numerical Jacobian from >500 fields to
# a few independent color groups; fixed pose priors remove gauge collapse.
N=len(ii);M=len(ci);J=lil_matrix((3*N+2*M+6*n,6*n+3*m),dtype=int)
for t,(i,j) in enumerate(zip(ii,jj)):
 for a in (2*t,2*t+1,2*N+t):J[a,6*i:6*i+6]=1;J[a,6*n+3*j:6*n+3*j+3]=1
for t,i in enumerate(ci):J[3*N+2*t:3*N+2*t+2,6*i:6*i+6]=1
for i in range(n):
 for k in range(3):J[3*N+2*M+3*i+k,6*i+k]=1;J[3*N+2*M+3*n+3*i+k,6*i+3+k]=1
a0=np.r_[np.zeros(6*n),P0.ravel()];lo=np.r_[np.tile([-2,-1.2,-2,-.09,-.09,-.09],n),np.full(3*m,-4000.)];hi=np.r_[np.tile([2,1.2,2,.09,.09,.09],n),np.full(3*m,4000.)]
def metrics(a):
 c,r,X=decode(a);up,z=project(X[Jobs],c[Iobs],r[Iobs],K[Iobs]);er=np.linalg.norm(up-Uobs,axis=1);uv0,_=project(vp,c[vi],r[vi],K[vi]);er0=np.linalg.norm(uv0-vu,axis=1)*512/2016
 return {'trainMedianPxHalfNative':float(np.median(er[train])),'reservedTrackMedianPxHalfNative':float(np.median(er[~train])) if (~train).any() else None,'oldReservedLampMedianPx512':float(np.median(er0)),'oldReservedLampErrorsPx512':er0.tolist(),'negativeDepthObservations':int((z<=0).sum())}
before=metrics(a0);print('before',before,flush=True)
fit=least_squares(cost,a0,jac_sparsity=J.tocsr(),bounds=(lo,hi),loss='soft_l1',f_scale=2.,x_scale='jac',max_nfev=85,verbose=1)
after=metrics(fit.x);print('after',after,flush=True);c,r,X=decode(fit.x);qual=bool(after['negativeDepthObservations']==0 and after['reservedTrackMedianPxHalfNative'] is not None and after['reservedTrackMedianPxHalfNative']<8. and after['oldReservedLampMedianPx512']<9.)
poses={im.name:{'id':S[im.name]['id'],'C':c[i].tolist(),'R':r[i].tolist(),'Knormalized':[K[i,0]/2016,K[i,0]/1512,K[i,1]/2016,K[i,2]/1512],'radial':K[i,3:].tolist(),'candidateOnly':True} for i,im in enumerate(ims)}
(p/'prior-bundle-poses-1351-private.json').write_text(json.dumps({'qualifiedMetricCandidate':qual,'poses':poses},indent=2));np.savez_compressed(p/'prior-bundle-points-1351-private.npz',positions=X,colors=colors,trackIds=ids)
rep={'metricCrossStationTracks':len(P0),'trainFeatureObservations':int(train.sum()),'reservedFeatureObservations':int((~train).sum()),'before':before,'after':after,'qualifiedMetricCandidate':qual,'maximumCameraCorrectionM':float(np.linalg.norm(c-Cs,axis=1).max()),'limits':'Prior-constrained metric candidate; old lamp controls approximate. Reserved track observations are within training cameras, not appearance holdouts. Separate southern model not aligned. No new actual render or dense geometry claim.'};(p/'prior-bundle-1351-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
