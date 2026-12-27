"""Derive tileable stone grain and measured course spacing from the actual
observed rectified retaining-wall atlas. Inferred continuation on unseen
wall faces, separate from the directly observed source atlas."""
import cv2,numpy as np,json
from scipy.signal import find_peaks
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');img=cv2.imread(str(O/'stairwall-native-stone-atlas-private.png'),-1);rgb=img[:,:,:3].astype(np.float32)/255;alpha=img[:,:,3]>225;H,W=alpha.shape
r=json.load(open(O/'stairwall-native-stone-atlas-public.json'));density=W/r['worldWidthM'];vden=H/r['worldHeightM']
lum=np.float32(np.sum(rgb*[.0722,.7152,.2126],axis=2))
# Strong actual near-vertical stone seam candidates in the exposed upper
# band, away from old signage and atlas outer mask.
good=cv2.erode(alpha.astype(np.uint8),np.ones((5,5),np.uint8))>0
grad=np.abs(cv2.Sobel(lum,cv2.CV_32F,1,0,ksize=3));sel=(np.arange(H)[:,None]>=12)&(np.arange(H)[:,None]<120)&good
g=np.sum(grad*sel,axis=0)/np.maximum(sel.sum(0),1);g=cv2.GaussianBlur(g[None,:].astype(np.float32),(9,1),1.6)[0]
peaks,_=find_peaks(g,distance=int(density*.65),prominence=float(np.quantile(g,.7))*.65)
peaks=peaks[(peaks>35)&(peaks<W-35)]
dy=np.abs(cv2.Sobel(lum,cv2.CV_32F,0,1,ksize=3));sel2=good&(np.arange(W)[None,:]>35)&(np.arange(W)[None,:]<W-35);score=np.sum(dy*sel2,axis=1)/np.maximum(sel2.sum(1),1);yp,_=find_peaks(score,distance=int(vden*.20),prominence=float(np.quantile(score,.7))*.55);yp=yp[(yp>15)&(yp<H-15)]
print('seams px',peaks,yp,'spacing meters',np.diff(peaks)/density,np.diff(yp)/vden)
# Read clean observed stone patches. Avoid signs, vents, broad shadows,
# high-contrast joints and alpha-fills. Patches are texture evidence only.
bounds={'upper':[(232,24,450,112),(570,22,790,102),(952,19,1140,91)],'lower':[(15,294,150,411),(780,298,1000,398),(1120,306,1400,430)]}
rng=np.random.default_rng(1979);stats=[]
for key,boxes in bounds.items():
 patches=[];pixels=0
 for x,y,X,Y in boxes:
  P=rgb[y:Y,x:X];M=alpha[y:Y,x:X]
  if M.mean()<.72:continue
  # Remove measured low-frequency illumination; true small-scale color
  # variation retained. Use only directly observed masks.
  L=np.sum(P*[.0722,.7152,.2126],axis=2);L0=cv2.GaussianBlur(L.astype(np.float32),(0,0),10);d=L-L0
  if M.any():
   mean=np.mean(d[M]);d=np.clip(d-mean,-.075,.075);patches.append(d);pixels+=int(M.sum())
 if not patches:raise RuntimeError(key)
 # Seamless periodic quilt of actual native grain; reflected observations
 # and blended periodic patches avoid obvious repeated rectangular seams.
 N=512;out=np.zeros((N,N),np.float32);weight=np.zeros_like(out)
 for k in range(48):
  p=patches[k%len(patches)]
  if k%2:p=np.fliplr(p)
  if k%3==0:p=np.flipud(p)
  p=cv2.resize(p,(128,128),interpolation=cv2.INTER_LINEAR);w=np.outer(np.hanning(128),np.hanning(128)).astype(np.float32);x=int(rng.integers(0,N));y=int(rng.integers(0,N));xx=(np.arange(128)+x)%N;yy=(np.arange(128)+y)%N
  out[np.ix_(yy,xx)]+=p*w;weight[np.ix_(yy,xx)]+=w
 d=np.divide(out,np.maximum(weight,1e-5));d=cv2.GaussianBlur(np.pad(d,6,mode='wrap'),(0,0),.7)[6:-6,6:-6]
 base=np.array([.40,.43,.44]) if key=='upper' else np.array([.23,.25,.255]);albedo=np.clip(base[None,None,:]+d[...,None]*1.5,.10,.69);s=np.where(albedo<=.0031308,12.92*albedo,1.055*albedo**(1/2.4)-.055)
 cv2.imwrite(str(O/f'stairwall-{key}-inferred-physical-granite-private.png'),np.uint8(s*255));cv2.imwrite(str(O/f'stairwall-{key}-inferred-physical-granite-height-private.png'),np.uint8(np.clip(.5+d*3,0,1)*255))
 stats.append({'material':key,'observedPatchPixels':pixels,'sourcePatchCount':len(patches),'linearBaseColorRGB':base[::-1].tolist(),'grainP95P05':float(np.quantile(d,.95)-np.quantile(d,.05))})
strong=peaks[g[peaks]>.09];strongSpacing=np.diff(strong)/density
rep={'strongVerticalSeamsM':(strong/density).tolist(),'strongVerticalSpacingM':strongSpacing.tolist(),'strongVerticalMedianSpacingM':float(np.median(strongSpacing)),'upperCourseSpacingM':float((yp[1]-yp[0])/vden),'limits':'Actual observed rectified retaining-wall stone patch evidence, normalized to existing physical materials and quilted into an inferred lighting-neutral seamless grain. Courses measured approximately from visible atlas edges; unobserved adjoining walls still inferred.','observedVerticalSeamCandidatesM':(peaks/density).tolist(),'observedHorizontalSeamCandidatesM':(yp/vden).tolist(),'verticalSeamSpacingM':(np.diff(peaks)/density).tolist(),'horizontalSeamSpacingM':(np.diff(yp)/vden).tolist(),'materials':stats}
(O/'stairwall-physical-stone-evidence-public.json').write_text(json.dumps(rep,indent=2));print(rep)
