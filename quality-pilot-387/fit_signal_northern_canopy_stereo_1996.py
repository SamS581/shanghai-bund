"""Triangulate actual distinctive canopy features between training source
photos, using calibrated poses and a geographic visual-hull prior. Do not
fill unsupported hull depth. Reserve photos do not enter the fit."""
from pathlib import Path
import numpy as np,cv2,json
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=q['C'],q['A'],q['K'];H=np.load(R/'northern-canopy-hull-private.npz');hull=H['points'];tree=cKDTree(hull)
M=json.loads((R/'northern-canopy-training-contours-private.json').read_text());crop=np.array(M['previewCropXYXY']);size=np.array(M['previewSize']);sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.012,edgeThreshold=15);F={}
for i in map(int,q['rows']):
 im=cv2.imread(str(R/f'northern-canopy-training{i}-private.jpg'));a=im[...,::-1].astype(float)/255;r,g,b=a.transpose(2,0,1);lum=a@np.array([.2126,.7152,.0722]);mark=np.array(M['contours'][str(i)])*((crop[2:]-crop[:2])/size)+crop[:2];x=np.arange(im.shape[1]);y=np.arange(im.shape[0])[:,None];top=np.interp(x,mark[:,0],mark[:,1]);zone=(x[None,:]>=mark[0,0])&(x[None,:]<=mark[-1,0])&(y>=top[None,:]-8)&(y<top[None,:]+180)
 mask=((g>r*.86)&(g>b*1.075)&(lum<.43)&(lum>.015)&zone).astype('uint8')*255;mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8));kp,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
 F[i]=(np.array([k.pt for k in kp]),desc,mask);print('features',i,len(kp),flush=True)
def rays(uv):
 z=np.c_[(uv-K[:2,2])/K[0,0],np.ones(len(uv))]@A;return z/np.linalg.norm(z,axis=1,keepdims=True)
matcher=cv2.BFMatcher();points=[];records=[]
rows=list(F)
for ai,i in enumerate(rows):
 for j in rows[ai+1:]:
  if np.linalg.norm(C[i]-C[j])<1.0:continue
  ui,di,_=F[i];uj,dj,_=F[j]
  if di is None or dj is None or len(di)<2 or len(dj)<2:continue
  a=matcher.knnMatch(di,dj,k=2);b=matcher.knnMatch(dj,di,k=2);rev={m.queryIdx:m.trainIdx for m,n in b if m.distance<.75*n.distance};pairs=[(m.queryIdx,m.trainIdx)for m,n in a if m.distance<.75*n.distance and rev.get(m.trainIdx)==m.queryIdx]
  if not pairs:continue
  idx=np.array(pairs);r1=rays(ui[idx[:,0]]);r2=rays(uj[idx[:,1]]);base=C[j]-C[i];dot=(r1*r2).sum(1);den=1-dot**2;g1=r1@base;g2=r2@base;ta=(g1-dot*g2)/np.maximum(den,1e-9);tb=(dot*g1-g2)/np.maximum(den,1e-9); p1=C[i]+ta[:,None]*r1;p2=C[j]+tb[:,None]*r2;p=(p1+p2)/2;sep=np.linalg.norm(p1-p2,axis=1);dist,_=tree.query(p);ang=np.rad2deg(np.arccos(np.clip(dot,-1,1)));good=(ta>2)&(tb>2)&(ta<90)&(tb<90)&(ang>1.5)&(sep<.4)&(dist<.9)
  for pp,aa,ss0 in zip(p[good],ang[good],sep[good]):
   points.append(pp);records.append((i,j,float(aa),float(ss0)))
  print('pair',i,j,'mutual',len(p),'qualified',int(good.sum()),flush=True)
P=np.array(points);assert P.size
keepcount=np.zeros(len(P),int)
for i,(_,_,mask) in F.items():
 a=(P-C[i])@A.T;uv=np.rint(a[:,:2]/np.maximum(a[:,2,None],1e-5)*K[0,0]+K[:2,2]).astype(int);valid=(a[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<mask.shape[1])&(uv[:,1]>=0)&(uv[:,1]<mask.shape[0]);u=uv[valid];keepcount[valid]+=mask[u[:,1],u[:,0]]>0
keep=keepcount>=4;P=P[keep];rec=np.array(records)[keep];assert len(P)
# Voxel support remains separate from actual sparse stereo points. Use a
# bounded 1.6m local neighborhood; isolate newly measured crown volume.
d,_=cKDTree(P).query(hull);supported=hull[d<=1.6]
np.savez_compressed(R/'northern-canopy-stereo-private.npz',points=P,records=rec,supportedHull=supported)
rep={'limits':'Calibrated pairwise sparse feature triangulation, mutual descriptors, positive depth, ray-angle and closest-ray gates. Four or more source canopy masks corroborate. Hull-neighbor voxels are inferred, not measured depth. No held-out frame used.','trainingCameras':len(F),'matchedTriangulations':len(points),'fourViewMaskQualified':len(P),'medianRaySeparationM':float(np.median(rec[:,3])),'medianConvergenceDeg':float(np.median(rec[:,2])),'boundedHullVoxels':len(supported),'originalHullVoxels':len(hull)}
(R/'northern-canopy-stereo-public.json').write_text(json.dumps(rep,indent=2));print(rep)
