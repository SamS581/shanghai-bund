"""Train-only spherical feature registration at existing/new Bund join.
Old poses fixed; new horizontal positions fixed; refine rotation and y.
Reserve 20% of gated matches, never open whole-photo holdout colors.
"""
import json,numpy as np,cv2
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'west-join-feature-refine-1513';d.mkdir(exist_ok=True)
O=json.load(open('capture/poses.json'))['poses'];N=json.load(open(p/'camera-registration-1505/journey-registered-poses-1505-private.json'));old=sorted([q for q in O if q['role']=='train'],key=lambda q:q['cameraLocalM'][2])[-8:];new=sorted([q for q in N if q['role']=='train-candidate'and q['sequence']!='r2KyS04ZVvRltxAJsOonIe'],key=lambda q:q['candidateCameraLocalM'][2])[:16]
files={f.stem:f for folder in(p/'original-panoramas-1497',p/'original-panoramas-1504')for f in folder.glob('*.jpg')};cam=[];features=[];sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.025,edgeThreshold=10);cv2.setNumThreads(1)
for q in old+new:
 isold=q in old;id=q['id'];path=Path('native-route-train')/(id+'.jpg')if isold else files[id];C=q['cameraLocalM']if isold else q['candidateCameraLocalM'];R=q['rotationCameraToWorld'];im=cv2.imread(str(path),cv2.IMREAD_REDUCED_COLOR_4);assert im is not None;g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);H,W=g.shape;mask=np.zeros_like(g);mask[int(H*.12):int(H*.82)]=255
 if isold:
  lab=cv2.imread(str(Path('capture/train')/(id+'-labels.png')),cv2.IMREAD_GRAYSCALE)
  if lab is not None:
   L=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);mask[(L>=11)&(L<=18)]=0
 kp,des=sift.detectAndCompute(g,mask);pts=np.array([x.pt for x in kp]);theta=(pts[:,0]+.5)/W*2*np.pi;el=(.5-(pts[:,1]+.5)/H)*np.pi;rays=np.stack([np.sin(theta)*np.cos(el),np.sin(el),-np.cos(theta)*np.cos(el)],1);cam.append({'id':id,'old':isold,'C':C,'R':R,'featureCount':len(kp)});features.append((rays,des));print('feature',id,len(kp),isold,flush=True)
C0=np.array([q['C']for q in cam]);R0=np.array([q['R']for q in cam]);I=[];J=[];A=[];B=[];rows=[];bf=cv2.BFMatcher(cv2.NORM_L2)
for i in range(len(cam)):
 for j in range(i+1,min(i+4,len(cam))):
  if cam[i]['old']and cam[j]['old']:continue
  base=C0[j]-C0[i];bl=np.linalg.norm(base)
  if not 2<=bl<=16:continue
  ra,da=features[i];rb,db=features[j]
  if da is None or db is None:continue
  ab=bf.knnMatch(da,db,k=2);ba=bf.knnMatch(db,da,k=2);rev={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.75*n.distance};pair=np.array([(m.queryIdx,m.trainIdx)for m,n in ab if m.distance<.75*n.distance and rev.get(m.trainIdx)==m.queryIdx])
  if len(pair)<15:continue
  a=ra[pair[:,0]];b=rb[pair[:,1]];u=a@R0[i].T;v=b@R0[j].T;nrm=np.cross(base,u);ep=np.abs(np.sum(v*nrm,axis=1)/np.maximum(np.linalg.norm(nrm,axis=1),1e-8));c=np.sum(u*v,axis=1);U=u@base;V=v@base;den=np.maximum(1-c*c,1e-8);ta=(U-c*V)/den;tb=(c*U-V)/den
  ok=(ep<.022)&(ta>7)&(tb>7)&(ta<450)&(tb<450)&(den>2e-6)&(u[:,1]>-.23)&(v[:,1]>-.23);a=a[ok];b=b[ok]
  if len(a)<15:continue
  if len(a)>350:ix=np.linspace(0,len(a)-1,350).astype(int);a=a[ix];b=b[ix]
  I.extend([i]*len(a));J.extend([j]*len(a));A.extend(a);B.extend(b);rows.append({'first':cam[i]['id'],'second':cam[j]['id'],'baselineM':float(bl),'gatedPairs':len(a),'crossesJoin':cam[i]['old']!=cam[j]['old']});print('pair',i,j,len(a),flush=True)
I=np.array(I,'i4');J=np.array(J,'i4');A=np.asarray(A);B=np.asarray(B);assert len(A)>300 and sum(q['crossesJoin']for q in rows)>=2
rng=np.random.default_rng(1513);reserve=rng.random(len(A))<.20;train=~reserve;offset=len(old);nn=len(cam)-offset
def predict(x):
 p=x.reshape(nn,4);C=C0.copy();C[offset:,1]+=p[:,3];R=R0.copy();R[offset:]=Rotation.from_rotvec(p[:,:3]).as_matrix()@R[offset:];u=np.einsum('nij,nj->ni',R[I],A);v=np.einsum('nij,nj->ni',R[J],B);nrm=np.cross(C[J]-C[I],u);return np.sum(v*nrm,axis=1)/np.maximum(np.linalg.norm(nrm,axis=1),1e-8)
def obj(x):
 p=x.reshape(nn,4);return np.r_[predict(x)[train]*1000,(p[:,:3]*16).ravel(),p[:,3]*1.8]
ix=np.flatnonzero(train);sp=lil_matrix((len(ix)+4*nn,4*nn),dtype='i1')
for row,k in enumerate(ix):
 for j in (I[k],J[k]):
  if j>=offset:sp[row,4*(j-offset):4*(j-offset)+4]=1
for k in range(nn):
 for j in range(3):sp[len(ix)+3*k+j,4*k+j]=1
 sp[len(ix)+3*nn+k,4*k+3]=1
zero=np.zeros(4*nn);lim=np.tile([.025,.025,.025,.65],nn);before=predict(zero);fit=least_squares(obj,zero,bounds=(-lim,lim),loss='soft_l1',f_scale=2.,jac_sparsity=sp.tocsr(),max_nfev=75);after=predict(fit.x);params=fit.x.reshape(nn,4)
def met(r,sel):
 q=np.arcsin(np.clip(abs(r[sel]),0,1))*180/np.pi;return{'medianDeg':float(np.median(q)),'p90Deg':float(np.quantile(q,.9)),'samples':int(sel.sum())}
mb=met(before,reserve);ma=met(after,reserve);rep={'fixedOldTrainPoses':len(old),'newTrainCameraCandidates':nn,'matchedPairs':len(rows),'crossJoinPairs':sum(q['crossesJoin']for q in rows),'acceptedMatchObservations':len(A),'trainBefore':met(before,train),'trainAfter':met(after,train),'featureReserveBefore':mb,'featureReserveAfter':ma,'featureReserveMedianReductionPct':100*(1-ma['medianDeg']/mb['medianDeg']),'fitMaxRotationDeg':float(np.max(np.linalg.norm(params[:,:3],axis=1))*180/np.pi),'fitVerticalOffsetRangeM':np.quantile(params[:,3],[0,.5,1]).tolist(),'solverSuccess':bool(fit.success),'limits':'Actual train-only matched features, reserve match observations not held-out photographs. Pairwise epipolar fit with regularization, not unique static tracks or true altitude. Dense geometry and independent whole-photo render still needed.'}
(d/'join-refine-1513-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(d/'join-observations-1513-private.npz',I=I,J=J,A=A,B=B,train=train,correctedParams=params,baselineC=C0,baselineR=R0);(d/'camera-list-1513-private.json').write_text(json.dumps(cam,indent=2));print(rep,flush=True)
