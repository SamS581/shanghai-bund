"""Register expanded train-only pavement orthorectifications, using a
strict 1.8m spatial prior, mutual SIFT matches and pairwise independent
reserved features. Global bounded similarity fit through qualified
edges, absolute alignment remains approximate. Cross-station bridge
required before merging actual day ground colors."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'ground-register-1359';o.mkdir(exist_ok=True);Z=np.load(p/'expanded-ground-1356/coverage-1356-private.npz');M=Z['masks'];C=Z['colors'];N=list(Z['names']);groups=Z['groups'];step=float(Z['step']);H,W=M.shape[1:];cv2.setNumThreads(2);rng=np.random.default_rng(1359)
S=[];bf=cv2.BFMatcher(cv2.NORM_L2);sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.005,edgeThreshold=12)
for a,m in zip(C,M):
 g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);g=cv2.createCLAHE(2.0,(16,16)).apply(g);mask=cv2.erode(m.astype('u1')*255,np.ones((7,7),'u1'));kp,de=sift.detectAndCompute(g,mask);S.append((np.array([k.pt for k in kp],'f4'),de));print('features',len(kp),flush=True)
rows=[];edges=[]
for i in range(len(N)):
 for j in range(i):
  overlap=(M[i]&M[j]).sum()*step**2
  if overlap<4:continue
  X,dx=S[i];Y,dy=S[j]
  if dx is None or dy is None or len(X)<10 or len(Y)<10:continue
  # Limit repetitive paving matches by actual approximate metric position.
  R=np.linalg.norm(X[:,None,:]-Y[None,:,:],axis=-1);mask=(R<1.8/step).astype('u1');m1=bf.knnMatch(dx,dy,k=2,mask=mask);m2=bf.knnMatch(dy,dx,k=2,mask=mask.T.copy());rev={a.queryIdx:a.trainIdx for z in m2 if len(z)==2 for a,b in [z] if a.distance<.77*b.distance}
  pairs=np.array([(a.queryIdx,a.trainIdx) for z in m1 if len(z)==2 for a,b in [z] if a.distance<.77*b.distance and rev.get(a.trainIdx)==a.queryIdx])
  if len(pairs)<20:continue
  X0=X[pairs[:,0]];Y0=Y[pairs[:,1]];t=rng.random(len(pairs))<.75
  if t.sum()<14 or (~t).sum()<5:continue
  A,m=cv2.estimateAffinePartial2D(X0[t],Y0[t],method=cv2.RANSAC,ransacReprojThreshold=4.5,maxIters=3000,confidence=.998,refineIters=20)
  if A is None:continue
  before=np.linalg.norm(X0-Y0,axis=1)*step;after=np.linalg.norm(X0@A[:,:2].T+A[:,2]-Y0,axis=1)*step;scale=np.linalg.norm(A[:2,0]);ang=np.degrees(np.arctan2(A[1,0],A[0,0]));mid=X0[t].mean(0);shift=np.linalg.norm(A[:,:2]@mid+A[:,2]-mid)*step
  qual=bool(m.sum()>=12 and np.median(after[~t])<min(.20,np.median(before[~t])*.85) and .90<scale<1.10 and abs(ang)<6 and shift<1.8 and (after[t]<.18).mean()>.45)
  row={'i':i,'j':j,'sourceI':N[i],'sourceJ':N[j],'crossStation':bool(groups[i]!=groups[j]),'overlapM2':float(overlap),'matches':len(pairs),'trainInliers':int(m.sum()),'reservedMatches':int((~t).sum()),'reservedBeforeM':float(np.median(before[~t])),'reservedAfterM':float(np.median(after[~t])),'scale':float(scale),'angleDeg':float(ang),'shiftM':float(shift),'qualified':qual,'A':A.tolist()};rows.append(row)
  if qual:
   train=t&(after<.18);edges.append({'i':i,'j':j,'X':X0[train],'Y':Y0[train],'XR':X0[~t],'YR':Y0[~t],'row':row})
   print('qualified',N[i],N[j],row['crossStation'],row['trainInliers'],round(row['reservedAfterM'],3),flush=True)
# Largest connected set; prioritize component containing both stations.
comp=[]
for i in range(len(N)):
 v={i}
 while True:
  v2=v|{e['j'] for e in edges if e['i'] in v}|{e['i'] for e in edges if e['j'] in v}
  if v2==v:break
  v=v2
 if v not in comp:comp.append(v)
component=max(comp,key=lambda v:(len({int(groups[i]) for i in v}),len(v)));E=[e for e in edges if e['i'] in component and e['j'] in component];ids=sorted(component);idx={i:j for j,i in enumerate(ids)}
rep={'pairRows':rows,'qualifiedEdges':len(edges),'qualifiedCrossStationEdges':sum(e['row']['crossStation'] for e in edges),'connectedSources':[N[i] for i in ids],'connectedGroups':len({int(groups[i]) for i in ids}),'limits':'Train-only ortho feature registration, bounded pairwise similarity and globally regularized consensus. Reserved pair features are geometric checks within train images, not whole-photo appearance reserves.'}
if len(ids)<2 or not E:
 (o/'registration-1359-public.json').write_text(json.dumps(rep,indent=2));raise SystemExit
# Parameter transformation centered at each source feature centroid; global
# metric position prior prevents arbitrary atlas drift. Use tree initializer.
cent={i:np.mean(S[i][0],axis=0) for i in ids};T={ids[0]:np.eye(3)}
while len(T)<len(ids):
 opts=[]
 for e in E:
  i,j=e['i'],e['j'];A=np.vstack([e['row']['A'],[0,0,1]])
  if j in T and i not in T:opts.append((e['row']['trainInliers'],i,T[j]@A))
  if i in T and j not in T:opts.append((e['row']['trainInliers'],j,T[i]@np.linalg.inv(A)))
 if not opts:break
 _,i,A=max(opts,key=lambda x:x[0]);T[i]=A
x0=[]
for i in ids:
 A=T[i];c=cent[i];d=(A[:2,:2]@c+A[:2,2]-c)*step;x0.extend([*np.clip(d,-1.7,1.7),np.clip(np.arctan2(A[1,0],A[0,0]),-.09,.09),np.clip(np.log(np.linalg.norm(A[:2,0])),-.09,.09)])
def warp(x,i,P):
 a=x[idx[i]*4:idx[i]*4+4];c=cent[i];co,si=np.cos(a[2]),np.sin(a[2]);R=np.array([[co,-si],[si,co]])*np.exp(a[3]);return (P-c)@R.T+c+a[:2]/step
def cost(x):
 r=[]
 for e in E:r.extend(((warp(x,e['i'],e['X'])-warp(x,e['j'],e['Y']))*step/.08).ravel())
 for j in range(len(ids)):
  a=x[j*4:j*4+4];r.extend([a[0]/.45,a[1]/.45,a[2]/.045,a[3]/.055])
 return np.array(r)
lo=np.tile([-1.8,-1.8,-.105,-.12],len(ids));hi=-lo;fit=least_squares(cost,x0,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=100);x=fit.x;rv=[];mat={}
for e in E:
 before=np.linalg.norm(e['XR']-e['YR'],axis=1)*step;after=np.linalg.norm(warp(x,e['i'],e['XR'])-warp(x,e['j'],e['YR']),axis=1)*step;rv.append({'i':N[e['i']],'j':N[e['j']],'crossStation':e['row']['crossStation'],'beforeMedianM':float(np.median(before)),'afterMedianM':float(np.median(after)),'reservedCount':len(before)})
for i in ids:
 a=x[idx[i]*4:idx[i]*4+4];c=cent[i];co,si=np.cos(a[2]),np.sin(a[2]);R=np.array([[co,-si],[si,co]])*np.exp(a[3]);t=c+a[:2]/step-R@c;mat[N[i]]=np.c_[R,t].tolist()
cross=[q for q in rv if q['crossStation']];rep.update({'globalReservedEdgeRows':rv,'globalMedianReservedM':float(np.median([q['afterMedianM'] for q in rv])),'crossStationGlobalMedianReservedM':float(np.median([q['afterMedianM'] for q in cross])) if cross else None,'qualifiedCrossStationBridge':bool(cross and np.median([q['afterMedianM'] for q in cross])<.23),'globalTransformsAtGridStepM':step})
(o/'registration-1359-public.json').write_text(json.dumps(rep,indent=2));(o/'transforms-1359-private.json').write_text(json.dumps({'matrix':mat,'boundsXZ':Z['bounds'].tolist(),'step':step,'qualifiedCrossStationBridge':rep['qualifiedCrossStationBridge']},indent=2));print({k:v for k,v in rep.items() if k not in ('pairRows','globalReservedEdgeRows')},flush=True)
