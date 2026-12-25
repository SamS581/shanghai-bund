"""Training-only multi-view registration of prominent red masonry facade
south of HSBC. Actual matched interior windows/cornice features, calibrated
source rays, vertical plane fit. Identity not assumed and no heldout photo
used. Output candidate geometry only; verify against existing map."""
import cv2,numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
cv2.setNumThreads(1);p=Path('quality-pilot-387/south-plaza-structure-856');d=Path('quality-pilot-387/south-red-facade-864');d.mkdir(exist_ok=True)
M={q['key']:q for q in json.load(open(p/'manifest-private.json'))['sources']}
# Front two brick storeys only, exclude vegetation, roof and oblique side.
polys={
 'view-175':[(586,315),(738,314),(738,374),(586,379)],
 'view-183':[(512,309),(680,303),(680,366),(512,371)],
 'view-191':[(397,296),(563,294),(563,361),(397,367)],
 'view-199':[(239,293),(432,290),(432,356),(239,353)],
 'view-207':[(61,291),(301,291),(301,361),(61,370)]
}
sift=cv2.SIFT_create(nfeatures=2200,contrastThreshold=.008,edgeThreshold=18)
images={};K={};D={};pts={}
for key,poly in polys.items():
 im=cv2.imread(str(p/(key+'.jpg')));mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],255)
 # 2x raster for feature localization; coordinates remain original 1152.
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);gray=cv2.resize(gray,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);ma=cv2.resize(mask,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST);kp,desc=sift.detectAndCompute(gray,ma)
 images[key]=im;K[key]=kp;D[key]=desc;pts[key]=np.array([q.pt for q in kp])/2
ref='view-191';matcher=cv2.BFMatcher();tracks={};stats={}
for key in polys:
 if key==ref:continue
 pairs=matcher.knnMatch(D[ref],D[key],k=2);pairs=[x for x,y in pairs if x.distance<.78*y.distance]
 if len(pairs)<6:continue
 A=np.float32([pts[ref][q.queryIdx] for q in pairs]);B=np.float32([pts[key][q.trainIdx] for q in pairs]);H,mask=cv2.findHomography(A,B,cv2.RANSAC,2.0,maxIters=5000,confidence=.995)
 if H is None:continue
 ok=mask.ravel()>0
 for n,q in enumerate(pairs):
  if ok[n]:tracks.setdefault(q.queryIdx,{ref:pts[ref][q.queryIdx]}).update({key:pts[key][q.trainIdx]})
 stats[key]={'ratioMatches':len(pairs),'consistentPlanarMatches':int(ok.sum())}
def ray(key,uv):
 q=M[key];w,h=q['imageSize'];v=np.array([(uv[0]-w/2)/q['focalPx'],(uv[1]-h/2)/q['focalPx'],1.]);v=np.asarray(q['rotationWorldToCamera']).T@v;return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def triang(track):
 A=np.zeros((3,3));B=np.zeros(3)
 for key,uv in track.items():
  C,v=ray(key,uv);P=np.eye(3)-np.outer(v,v);A+=P;B+=P@C
 X=np.linalg.lstsq(A,B,rcond=None)[0];errs=[]
 for key,uv in track.items():
  q=M[key];v=(X-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T
  if v[2]<0:return X,np.inf
  pred=v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2;errs.append(np.linalg.norm(pred-uv))
 return X,float(np.median(errs))
P=[];support=[];er=[]
for tr in tracks.values():
 if len(tr)<3:continue
 X,e=triang(tr)
 if e<2.1 and -130<X[0]<5 and -3<X[1]<55 and 200<X[2]<340:P.append(X);support.append(len(tr));er.append(e)
P=np.asarray(P);support=np.asarray(support);er=np.asarray(er);print('864 matched',stats,'multi-view points',len(P),flush=True)
if len(P)<6:raise RuntimeError('insufficient source-supported tracks')
# Vertical facade plane line RANSAC in XZ, score unique actual tracks.
rng=np.random.default_rng(864);XZ=P[:,[0,2]];best=None
for k in range(1500):
 a,b=rng.choice(len(P),2,replace=False);v=XZ[b]-XZ[a]
 if np.linalg.norm(v)<3:continue
 n=np.array([v[1],-v[0]])/np.linalg.norm(v)
 if n[0]<0:n=-n
 if n[0]<.70:continue
 e=np.abs((XZ-XZ[a])@n);ok=e<.65;score=int(ok.sum())
 if best is None or score>best[0]:best=(score,ok,n)
if best is None:raise RuntimeError('no vertical facade plane')
ok=best[1];center=np.median(XZ[ok],axis=0);_,_,v=np.linalg.svd(XZ[ok]-center,full_matrices=False);n=v[-1];n*=np.sign(n[0]);t=np.array([n[1],-n[0]]);e=np.abs((XZ-center)@n);ok=e<.7;report={'trainingFeatureStats':stats,'triangulatedTracks':len(P),'planeInliers':int(ok.sum()),'medianReprojectionPx':float(np.median(er[ok])),'planeMedianResidualM':float(np.median(e[ok])),'frontPlaneCenterXZ':center.tolist(),'eastNormalXZ':n.tolist(),'alongAxisXZ':t.tolist(),'limits':'Actual feature matching and vertical plane fit on five training crops; repeated windows and sidewall ambiguity may persist. Must compare existing mapped object/independent source; no finished geometry.'}
# Intersect reference manual cornice corners, lower band at first storey
# opening top. Geometry limits are approximate until verified.
q=M[ref];corners=[[397,296],[563,294],[563,361],[397,367]]
W=[]
for uv in corners:
 C,v=ray(ref,uv);k=np.dot(center-C[[0,2]],n)/np.dot(v[[0,2]],n);W.append((C+k*v).tolist())
report['sourcePlaneCornerWorldM']=W
(d/'fit-public.json').write_text(json.dumps(report,indent=2));np.savez_compressed(d/'triangulated-private.npz',positions=P,support=support,reprojectionPx=er,planeInliers=ok)
print(report,flush=True)
# Overlay projected accepted 3D observations on frozen training view crops.
g=Image.new('RGB',(1000,1000),(24,24,24));gd=ImageDraw.Draw(g)
for i,key in enumerate(polys):
 im=Image.open(p/(key+'.jpg')).convert('RGB');q=M[key];v=(P[ok]-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;uv=v[:,:2]/v[:,2:]*q['focalPx']+np.array(q['imageSize'])/2;dr=ImageDraw.Draw(im)
 for u,w in uv:dr.ellipse((u-2,w-2,u+2,w+2),fill='#0f0')
 x0=min(x for x,y in polys[key])-12;y0=min(y for x,y in polys[key])-20;x1=max(x for x,y in polys[key])+12;y1=max(y for x,y in polys[key])+20;im=im.crop((x0,y0,x1,y1));im.thumbnail((480,280));xx=i%2*500;yy=i//2*330;g.paste(im,(xx+8,yy+30));gd.text((xx+8,yy+10),key,fill='white')
g.save(d/'matched-source-proof-private.jpg',quality=94)
