"""Register wider CC0 2019 exposure using static architectural SIFT matches
to already calibrated near-coincident photo. Not an independent pose/baseline:
GPS and timestamps same. Derive a bounded rotation/focal calibration; held-out
feature residual measures inter-image registration, not absolute geometry."""
import cv2,numpy as np,json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
cv2.setNumThreads(1)
p=Path('quality-pilot-387/commons-walk-572');d=json.load(open(p/'hsbc-walk-1-calibration-597-private.json'))
sift=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.012)
def source(n):
 im=np.array(ImageOps.exif_transpose(Image.open(p/f'hsbc-walk-{n}.jpg')).convert('RGB').resize((1200,800)))
 # Architectural support at left and distant city; mask street/people/tree and sky.
 m=np.zeros((800,1200),'u1')
 poly=np.array([(0,65),(60,90),(116,225),(270,264),(294,130),(330,110),(354,132),(370,265),(425,303),(450,405),(520,385),(760,375),(760,463),(590,480),(350,487),(0,460)] if n==1 else [(0,70),(155,78),(260,166),(340,266),(390,288),(410,190),(444,133),(475,173),(500,282),(540,314),(770,380),(800,460),(450,485),(0,470)],'i4')
 cv2.fillPoly(m,[poly],255)
 k,x=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),m);return im,k,x
A,k1,x1=source(1);B,k3,x3=source(3)
matcher=cv2.BFMatcher();m=matcher.knnMatch(x1,x3,k=2);pairs=[(a.queryIdx,a.trainIdx) for a,b in m if a.distance<.73*b.distance]
u=np.array([k1[i].pt for i,j in pairs]);v=np.array([k3[j].pt for i,j in pairs]);rng=np.random.default_rng(609);perm=rng.permutation(len(u));tr=perm[:int(.8*len(u))];te=perm[int(.8*len(u)):]
H,inl=cv2.findHomography(u[tr],v[tr],cv2.USAC_MAGSAC,1.4)
def proj(H,uv):
 q=np.column_stack([uv,np.ones(len(uv))])@H.T;return q[:,:2]/q[:,2:]
hErr=np.linalg.norm(proj(H,u)-v,axis=1);fitids=tr[hErr[tr]<2.5]
K0=np.array(d['K']);R0=np.array(d['R']);C=np.array(d['cameraWorldM'])
rays=np.column_stack([u,np.ones(len(u))])@np.linalg.inv(K0).T
def pred(a,ids):
 R=Rotation.from_rotvec(a[:3]).as_matrix();xyz=rays[ids]@R.T;return xyz[:,:2]/xyz[:,2:]*a[3]+[600,400]
fit=least_squares(lambda a:(pred(a,fitids)-v[fitids]).ravel(),[0,-.12,0,1050],bounds=([-0.3,-0.5,-0.3,850],[.3,.5,.3,1250]),loss='soft_l1',f_scale=2)
a=fit.x;R=Rotation.from_rotvec(a[:3]).as_matrix()@R0;f=a[3];err=np.linalg.norm(pred(a,np.arange(len(u)))-v,axis=1);validtest=te[hErr[te]<2.5]
rep={'source':'Balon Greyjoy, 20191112 HSBC Building Bund walkway-3.jpg, CC0','cameraWorldM':C.tolist(),'R':R.tolist(),'K':[[float(f),0,600],[0,float(f),400],[0,0,1]],'size':[1200,800],'focalPx':float(f),'sourcePoseAnchor':'hsbc-walk-1 calibration 597 (near-coincident camera, absolute pose uncertainty retained)','matches':len(u),'trainingRobustHomographyInliers':len(fitids),'reservedRobustHomographyInliers':len(validtest),'trainingMedianPx':float(np.median(err[fitids])),'reservedMedianPx':float(np.median(err[validtest])),'homographyMedianTrainPx':float(np.median(hErr[fitids])),'homographyMedianReservePx':float(np.median(hErr[validtest])),'limits':'Relative pinhole fit restricted to same camera center; different crop/possible perspective correction. Heldout matches not independent photographic viewpoints. Historical lower street plaza.'}
rep['candidate']=bool(len(fitids)>60 and len(validtest)>20 and rep['reservedMedianPx']<4)
(p/'hsbc-walk-3-calibration-609-private.json').write_text(json.dumps(rep,indent=2))
im=Image.fromarray(B);draw=ImageDraw.Draw(im);pr=pred(a,validtest)
for x,y in zip(v[validtest],pr):
 draw.ellipse((x[0]-2,x[1]-2,x[0]+2,x[1]+2),outline='white');draw.ellipse((y[0]-2,y[1]-2,y[0]+2,y[1]+2),outline='magenta');draw.line((*x,*y),fill='green')
im.save(p/'hsbc-walk-3-calibration-609-overlay-private.jpg',quality=93)
print(json.dumps(rep,indent=2))
