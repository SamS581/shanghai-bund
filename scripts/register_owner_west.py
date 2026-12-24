"""Register owner-authorized daylight west-facing photos against independent
training-only captured 3D depth. Camera source images remain private. Hold out
match subset before pose refinement. Reject implausible geometric fits."""
import json,numpy as np,cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(2)
owner=Path('owner-restored/sam-bund-prepared');md={Path(q['name']).stem:q for q in json.load(open(owner/'private-metadata.json'))};west=json.load(open('west-surfaces-v2/west-photo-manifest.json'))
cal=json.load(open('bund-progress/data/reconstruction/owner-skyline-calibration.json'))['views'];A=[];B=[]
def gps(q):return np.array([(q['gpsLon']-121.486)*95200,(q['gpsLat']-31.24)*111000,1])
for q in cal:A.append(gps(md[q['name']]));B.append(np.array(q['cameraLocalM'])[[0,2]])
G=np.linalg.lstsq(A,B,rcond=None)[0];det=cv2.SIFT_create(nfeatures=7000,contrastThreshold=.024);bf=cv2.BFMatcher()
# Prepare only training source features from static western buildings.
cache={}
for q in west['sources']:
 im=np.asarray(Image.open('west-surfaces-v2/'+q['colorFile']).convert('RGBA'));sz=1024;small=cv2.resize(im,(sz,sz),interpolation=cv2.INTER_AREA);mask=np.uint8(small[:,:,3]>230)*255
 # Remove low geometry/inferred plant regions by depth support.
 dp=np.asarray(Image.open('west-surfaces-v2/'+q['depthFile']).convert('RGBA'));D=(dp[:,:,0].astype(np.float32)*256+dp[:,:,1])/65535*150;d0=cv2.resize(D,(sz,sz),interpolation=cv2.INTER_NEAREST);good=cv2.resize(dp[:,:,3],(sz,sz),interpolation=cv2.INTER_NEAREST)>128
 mask[(~good)|(d0<18)|(d0>140)]=0
 K,desc=det.detectAndCompute(cv2.cvtColor(small[:,:,:3],cv2.COLOR_RGB2GRAY),mask);cache[q['id']]=(q,K,desc,dp)
 print('source',q['id'],len(K),flush=True)
out=Path('owner-west-private');out.mkdir(exist_ok=True);results=[];rng=np.random.default_rng(42)
for i in [4269,4270,4271,4273,4274,4275,4276,4277]:
 name=f'IMG_{i}';p=md[name];xz=gps(p)@G;im=cv2.imread(str(owner/'images'/p['relativeImage']));h,w=im.shape[:2];scale=1400/max(w,h);im=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA);H,W=im.shape[:2];f=p['equivalent35MM']/43.27*np.hypot(W,H)
 K0=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]],float);kp,desc=det.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None);matches=[]
 for q,k,d,dp in [cache[t['id']] for t in sorted(west['sources'],key=lambda t:abs(t['cameraWorldM'][2]-xz[1]))[:14]]:
  if d is None or len(d)<8:continue
  m=bf.knnMatch(desc,d,k=2);D=(dp[:,:,0].astype(float)*256+dp[:,:,1])/65535*150;R=np.array(q['rotationWorldToCamera']);C=np.array(q['cameraWorldM']);N=dp.shape[0];f0=q['intrinsicsNormalized'][0]*N
  for pair in m:
   if len(pair)<2:continue
   a,b=pair
   if a.distance>.72*b.distance:continue
   x,y=np.array(k[a.trainIdx].pt)*N/1024;xx,yy=int(round(x)),int(round(y))
   if min(xx,yy)<2 or max(xx,yy)>=N-2:continue
   dep=D[yy,xx];dpatch=D[yy-1:yy+2,xx-1:xx+2]
   if dp[yy,xx,3]<128 or dep<18 or dep>140 or dpatch.max()-dpatch.min()>max(2,.045*dep):continue
   # Seed only points from low interpolation distance in depth pack.
   if dp[yy,xx,2]>24:continue
   P=(np.array([(x-N/2)/f0,(y-N/2)/f0,1])*dep)@R+C
   matches.append((a.queryIdx,a.distance,P,q['id']))
 # Keep one robust world correspondence per owner's image keypoint.
 uniq={}
 for j,dist,P,sid in matches:
  uniq.setdefault(j,[]).append((dist,P,sid))
 obj=[];pix=[];ids=[]
 for j,v in uniq.items():
  dist,P,sid=min(v,key=lambda v:v[0]);obj.append(P);pix.append(kp[j].pt);ids.append(sid)
 obj=np.asarray(obj,float);pix=np.asarray(pix,float);n=len(obj);print(name,'matches',n,'GPSprior',xz.tolist(),flush=True)
 if n<20:continue
 perm=rng.permutation(n);test=perm[:max(8,n//5)];train=perm[max(8,n//5):]
 ok,rv,tv,inliers=cv2.solvePnPRansac(obj[train],pix[train],K0,np.zeros(4),iterationsCount=5000,reprojectionError=9.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 if not ok or inliers is None or len(inliers)<15:print('rejected PnP',name,flush=True);continue
 ii=train[inliers.ravel()]
 def unpack(x):R=Rotation.from_rotvec(x[:3]).as_matrix();t=x[3:6];f1=x[6];k=x[7];return R,t,f1,k
 def project(x,P):
  R,t,f1,k=unpack(x);V=P@R.T+t;q=V[:,:2]/np.maximum(V[:,2,None],1e-4);q*=1+k*(q*q).sum(1)[:,None];return q*f1+[W/2,H/2],V[:,2]
 def residual(x):return (project(x,obj[ii])[0]-pix[ii]).ravel()
 start=np.r_[rv.ravel(),tv.ravel(),f,0.];lo=np.r_[np.full(6,-np.inf),f*.75,-.30];hi=np.r_[np.full(6,np.inf),f*1.28,.30]
 fit=least_squares(residual,start,bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=300);R,t,f1,k=unpack(fit.x);C=-R.T@t
 pred,d=project(fit.x,obj);err=np.linalg.norm(pred-pix,axis=-1);hold=err[test];good=(err<8)&(d>0);held=hold[hold<12]
 row={'name':name,'imageFile':p['relativeImage'],'size':[W,H],'cameraWorldM':C.tolist(),'worldToCamera':R.tolist(),'K':[[f1,0,W/2],[0,f1,H/2],[0,0,1]],'radial':k,'matchCount':n,'trainInliers':len(ii),'allInliers':int(good.sum()),'heldoutMatchCount':len(test),'heldoutMatchesWithin12px':len(held),'heldoutMedianValidPx':float(np.median(held)) if len(held) else None,'fitMedianPx':float(np.median(err[ii])),'gpsXZDisagreementM':float(np.linalg.norm(C[[0,2]]-xz))}
 print(row,flush=True);results.append(row)
 for j in np.flatnonzero(good):cv2.circle(im,tuple(np.int32(pix[j])),2,(0,255,0),-1)
 cv2.imwrite(str(out/(name+'-match.jpg')),im)
json.dump({'views':results,'limits':'Private owner photos. Training-only Mapillary 3D depth for cross-date SIFT registration; held-out correspondence residuals condition on RANSAC support, GPS prior uncertain. Do not publish original image metadata.'},open(out/'registration.json','w'),indent=2)
