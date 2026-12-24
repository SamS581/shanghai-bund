"""Register actual licensed day/night textures to the world-registered dusk
facade atlas using contrast-normalized matching. Reserve matched features for
checking geometric fit; repeated windows are not independent evidence unless
spatially distributed. Failed fits omitted, not forced into the scene."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
out=Path('historic-consensus-time');out.mkdir(exist_ok=True)
target=json.load(open('historic-consensus/manifest.json'));src={q['id']:q for q in json.load(open('historic-daynight/historic-facade-manifest.json'))['rows']};rows=[]
sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.018,edgeThreshold=12);matcher=cv2.BFMatcher(cv2.NORM_L2)
def prep(im,w,h):
 a=cv2.resize(im,(w,h),interpolation=cv2.INTER_CUBIC);alpha=np.uint8(a[:,:,3]>=128)*255;gray=cv2.cvtColor(a[:,:,:3],cv2.COLOR_RGB2GRAY);gray=cv2.createCLAHE(clipLimit=2.5,tileGridSize=(8,8)).apply(gray);return a,gray,cv2.erode(alpha,np.ones((7,7),np.uint8))
for q in target['rows']:
 id=q['id'];t=np.array(Image.open('historic-consensus/'+q['texture']).convert('RGBA'));h,w=t.shape[:2];scale=3;W,H=w*scale,h*scale;T,tg,tm=prep(t,W,H);tk,td=sift.detectAndCompute(tg,tm)
 if td is None:continue
 for mode in ['Day','Night']:
  f=src[id]['photo'+mode]
  if not f:continue
  S,sg,sm=prep(np.array(Image.open('historic-daynight/'+f).convert('RGBA')),W,H);sk,sd=sift.detectAndCompute(sg,sm)
  if sd is None:continue
  m1=matcher.knnMatch(sd,td,k=2);m2=matcher.knnMatch(td,sd,k=2);rev={m.queryIdx:m.trainIdx for m,n in m2 if m.distance<.79*n.distance};pairs=[m for m,n in m1 if m.distance<.79*n.distance and rev.get(m.trainIdx)==m.queryIdx]
  if len(pairs)<10:print(id,mode,'too few',len(pairs),flush=True);continue
  X=np.float32([sk[m.queryIdx].pt for m in pairs]);Y=np.float32([tk[m.trainIdx].pt for m in pairs]);rng=np.random.default_rng(2026);ix=rng.permutation(len(X));cut=int(.75*len(X));train,test=ix[:cut],ix[cut:]
  M,ms=cv2.findHomography(X[train],Y[train],cv2.USAC_MAGSAC,3.6,maxIters=10000,confidence=.999)
  if M is None:continue
  pred=cv2.perspectiveTransform(X[:,None,:],M)[:,0,:];err=np.linalg.norm(pred-Y,axis=1)/scale
  tr=(err[train]<1.6);te=(err[test]<2.2);pts=Y[train][tr];cover=np.ptp(pts,axis=0)/[W,H] if len(pts)>1 else [0,0]
  accept=tr.sum()>=9 and te.sum()>=3 and te.mean()>=.55 and min(cover)>.35 and np.median(err[test])<2.2
  print(id,mode,len(X),int(tr.sum()),int(te.sum()),round(float(np.median(err[test])),2),cover,accept,flush=True)
  if not accept:continue
  corners=np.float32([[[0,0],[W,0],[W,H],[0,H]]]);cc=cv2.perspectiveTransform(corners,M)[0];area=abs(cv2.contourArea(cc));ifok=np.isfinite(cc).all() and area/(W*H)>.45 and area/(W*H)<2.0
  if not ifok:continue
  # actual image resampled into target world grid; preserve unknown target
  # and source alpha, use same measured relief mesh. No synth night texture.
  warped=cv2.warpPerspective(S,M,(W,H),flags=cv2.INTER_CUBIC);warp=cv2.resize(warped,(w,h),interpolation=cv2.INTER_AREA);alpha=(warp[:,:,3]>180)&(t[:,:,3]>128);warp[:,:,3]=np.uint8(alpha)*255
  if alpha.sum()<200:continue
  name='historic-consensus-'+id+'-'+mode.lower()+'.webp';Image.fromarray(warp,'RGBA').save(out/name,quality=95)
  rows.append({'id':id,'mode':mode.lower(),'file':name,'trainMatches':len(train),'trainInliers':int(tr.sum()),'heldoutMatches':len(test),'heldoutInliers':int(te.sum()),'heldoutMedianPixels':float(np.median(err[test])),'coverage':float(alpha.sum()/max(1,(t[:,:,3]>128).sum())),'source':f})
json.dump({'rows':rows,'limits':'Actual day/night photo warps are checked with independently reserved matched features, not an independently captured new pose. World relief from dusk. Only accepted warps used.'},open(out/'report.json','w'),indent=2);print('accepted',len(rows))
