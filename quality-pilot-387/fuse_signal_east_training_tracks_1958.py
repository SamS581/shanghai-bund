"""Fuse long-baseline matches into independently reprojectable fixed 3D tracks.
Training cameras only for triangulation. Held-out photos are used once for
descriptor-only evaluation, never for geometry fitting or source selection.
"""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(6)
J=Path('journey-expansion-1493');O=J/'signal-east-multiview-1958'
d=np.load(O/'east-training-triangulation-private.npz');C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];K,A=d['K'],d['A'];F=K[0,0];cx,cy=K[0,2],K[1,2]
pairs=d['pairKeypoints'];pobs=d['observations']
parent={};coords={}
def root(a):
 if a not in parent:parent[a]=a
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
for (i,j,k,l),p in zip(pairs,pobs):
 a,b=(int(i),int(k)),(int(j),int(l));coords[a]=p[:2];coords[b]=p[2:4];parent[root(a)]=root(b)
groups={}
for a in parent:groups.setdefault(root(a),[]).append(a)
points=[];obs=[];errs=[]
def project(X,rows):
 d=(X-C[rows])@A.T
 return d[:,:2]/d[:,2,None]*F+np.array([cx,cy])
for g in groups.values():
 if len(g)<3 or len(set(x[0] for x in g))!=len(g):continue
 rows=np.array([x[0] for x in g]);p=np.array([coords[x] for x in g]);v=np.c_[(p[:,0]-cx)/F,(p[:,1]-cy)/F,np.ones(len(p))]@A;v/=np.linalg.norm(v,axis=1,keepdims=True)
 m=np.eye(3)-v[:,:,None]*v[:,None,:]
 try:X=np.linalg.solve(m.sum(0),np.einsum('nij,nj->i',m,C[rows]))
 except np.linalg.LinAlgError:continue
 e=np.linalg.norm(project(X,rows)-p,axis=1);depth=(X-C[rows])@A[2]
 if np.median(e)>2.5 or e.max()>7.5 or np.any((depth<180)|(depth>2600)) or not -4<X[1]<680:continue
 points.append(X);obs.append(g);errs.append(e.tolist())
points=np.array(points);print('fused',len(points),'obs',sum(map(len,obs)),flush=True)
np.savez_compressed(O/'east-fused-tracks-private.npz',world=points)
(O/'east-fused-observations-private.json').write_text(json.dumps({'observations':obs,'trainingErrors':errs}))
sift=cv2.SIFT_create(nfeatures=9000,contrastThreshold=.013,edgeThreshold=15)
bf=cv2.BFMatcher(cv2.NORM_L2)
features={}
def load(i):
 if i in features:return features[i]
 im=cv2.imread(str(O/f'view{i:02d}-private.jpg'));gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros_like(gray);mask[100:int(cy+12),75:-75]=255
 kp,d=sift.detectAndCompute(gray,mask);features[i]=(np.array([k.pt for k in kp]),d)
 return features[i]
report=[]
for test in [45,60,73,85]:
 # use nearest available training row for descriptor identity, but do not select by reprojection error.
 ranks=sorted({a[0] for group in obs for a in group},key=lambda i:np.linalg.norm(C[i]-C[test]))
 row=ranks[0];sel=[(k,a[1]) for k,group in enumerate(obs) for a in group if a[0]==row]
 p,desc=load(row);pt,dt=load(test);m=bf.knnMatch(desc[np.array(sel)[:,1]],dt,k=2)
 v=[(sel[a.queryIdx][0],b.trainIdx) for a,b2 in m if a.distance<.72*b2.distance for b in [a]]
 pred=np.array([project(points[k],np.array([test]))[0] for k,_ in v]);actual=pt[np.array(v)[:,1]];e=np.linalg.norm(pred-actual,axis=1)
 report.append({'reservedRow':test,'descriptorSource':row,'descriptorOnlyMatches':len(v),'medianPixels':float(np.median(e)),'p90Pixels':float(np.percentile(e,90)),'under5px':int((e<5).sum()),'under10px':int((e<10).sum())})
 print(report[-1],flush=True)
rep={'fusedTracks':len(points),'trainingObservations':sum(map(len,obs)),'medianTrainingPixels':float(np.median([x for v in errs for x in v])),'heldOut':report,'limits':'Sparse triangulated 3+ camera tracks; descriptor-only reserve correspondences may include repeated architectural texture and occluded or moving features. No reserve RGB used to fit.'}
(O/'east-fused-tracks-public.json').write_text(json.dumps(rep,indent=2))
