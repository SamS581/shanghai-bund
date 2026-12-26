"""Ground feature triangulation and overlapping local plane fit for
the extension to the real Jinling terminal. All source images train
role; geometry-reserved cameras excluded from fits. No full-photo
appearance holdouts used. Static semantic model is imperfect."""
import cv2,numpy as np,json,time
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-ground-1565';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));z=np.load(S/'west-full-corrected-1559-private.npz');C=z['C'];R=z['R'];files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.014,edgeThreshold=12);cv2.setNumThreads(2);features=[];t=time.time()
for i,q in enumerate(cam):
 im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_4);g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);H,W=g.shape;l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);assert l is not None and m is not None;l=cv2.resize(l,(W,H),interpolation=cv2.INTER_NEAREST);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_NEAREST);mask=((l<2)&(m>0)).astype('u1')*255;mask[:int(H*.54)]=0;mask[int(H*.88):]=0;kp,des=sift.detectAndCompute(g,mask)
 if len(kp):
  pt=np.array([x.pt for x in kp]);theta=(pt[:,0]+.5)/W*2*np.pi;el=(.5-(pt[:,1]+.5)/H)*np.pi;rays=np.stack([np.sin(theta)*np.cos(el),np.sin(el),-np.cos(theta)*np.cos(el)],1);features.append((rays,des))
 else:features.append((np.zeros((0,3)),None))
 print('ground features',i,len(kp),flush=True)
BF=cv2.BFMatcher(cv2.NORM_L2);pts=[];ids=[];pairs=[]
for i in range(len(cam)):
 for j in range(i+1,min(i+5,len(cam))):
  d=C[j]-C[i];L=np.linalg.norm(d)
  if not 1.6<L<14.:continue
  ra,da=features[i];rb,db=features[j]
  if da is None or db is None or len(da)<4 or len(db)<4:continue
  ab=BF.knnMatch(da,db,k=2);ba=BF.knnMatch(db,da,k=2);rev={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.74*n.distance};pair=np.array([(m.queryIdx,m.trainIdx)for m,n in ab if m.distance<.74*n.distance and rev.get(m.trainIdx)==m.queryIdx])
  if len(pair)<6:continue
  a=ra[pair[:,0]]@R[i].T;b=rb[pair[:,1]]@R[j].T;c=(a*b).sum(-1);A=a@d;B=b@d;den=np.maximum(1-c*c,1e-8);ta=(A-c*B)/den;tb=(c*A-B)/den;pa=C[i]+ta[:,None]*a;pb=C[j]+tb[:,None]*b;q=(pa+pb)*.5;err=np.linalg.norm(pa-pb,axis=1);ok=(ta>2)&(tb>2)&(ta<19)&(tb<19)&(err<.17)&(den>.001)&(q[:,1]>-5)&(q[:,1]<.5)&(C[i,1]-q[:,1]>2.8)&(C[i,1]-q[:,1]<6.2)
  if ok.sum()<3:continue
  pts.extend(q[ok]);ids.extend([[i,j]]*int(ok.sum()));pairs.append({'first':i,'second':j,'groundCandidates':int(ok.sum()),'medianRayGapM':float(np.median(err[ok]))});print('ground matches',i,j,int(ok.sum()),flush=True)
P0=np.array(pts);ids=np.array(ids,'i4')
assert len(P0)>300
path=C[:,[0,2]];st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))];tree=cKDTree(path);dd,jj=tree.query(P0[:,[0,2]]);S0=st[jj];reserve=(ids[:,0]%5==2)|(ids[:,1]%5==2);rng=np.random.default_rng(1565);rows=[]
for center in np.arange(10,st[-1]+20,35):
 k=(abs(S0-center)<28)&(dd<14);train=k&~reserve;test=k&reserve
 if train.sum()<40 or test.sum()<12:continue
 ref=np.median(P0[train][:,[0,2]],axis=0);A=np.c_[P0[:,0]-ref[0],P0[:,2]-ref[1],np.ones(len(P0))];Y=P0[:,1];idx=np.flatnonzero(train);best=None
 for it in range(400):
  ix=rng.choice(idx,3,replace=False)
  if abs(np.linalg.det(A[ix]))<.4:continue
  x=np.linalg.solve(A[ix],Y[ix])
  if abs(x[0])>.18 or abs(x[1])>.18:continue
  e=abs(A@x-Y);n=int((train&(e<.2)).sum())
  if best is None or n>best[0]:best=(n,x)
 if best is None:continue
 x=best[1];sel=train&(abs(A@x-Y)<.30);fit=least_squares(lambda p:(A[sel]@p-Y[sel]),x,loss='huber',f_scale=.075);e=abs(A@fit.x-Y)
 rows.append({'stationCenterM':float(center),'originXZ':ref.tolist(),'planeABC':fit.x.tolist(),'trainPoints':int(train.sum()),'reservePoints':int(test.sum()),'trainMedianM':float(np.median(e[train])),'reserveMedianM':float(np.median(e[test])),'reserveUnder20cmFraction':float((e[test]<.20).mean()),'fitSupportPoints':int(sel.sum()),'qualifiedCandidate':bool(np.median(e[test])<.30)})
print('local planes',rows,flush=True);np.savez_compressed(D/'west-ground-features-1565-private.npz',xyz=P0,cameraPairs=ids,reserve=reserve,path=path,station=st)
rep={'trainingCameras':len(cam),'matchedCameraPairs':len(pairs),'groundCandidatePoints':len(P0),'cameraNetworkLengthM':float(st[-1]),'firstCameraXZ':path[0].tolist(),'lastCameraXZ':path[-1].tolist(),'geometryReservedCameras':int(sum(i%5==2 for i in range(len(cam)))),'localPlanes':rows,'qualifiedPlaneCount':int(sum(q['qualifiedCandidate']for q in rows)),'limits':'Local ground candidates from imperfect semantic masks and multi-photo feature rays. Overlap bands are not a survey, and camera reserve is inside train role; separate whole-photo appearance tests required. No guaranteed walking path.'}
(D/'west-ground-1565-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
