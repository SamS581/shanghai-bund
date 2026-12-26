"""Prepare a bounded, source-scale texture candidate: rescale the
independently qualified light granite medium/coarse relative-luminance
bands. Keep unqualified fine light and all dark texture unchanged.
Existing repeatable licensed/source-derived texture, no new photo
projection or inferred absolute albedo. Fit only TRAIN source aggregate,
then compare held-back source camera spectrum. Actual render required.
"""
import json,numpy as np,cv2,hashlib
from PIL import Image
from pathlib import Path
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'route-native-joints-1399/grain-spectrum-1448';o=d/'candidate-1449';o.mkdir(exist_ok=True);D=json.load(open(d/'grain-spectrum-1448-public.json'));q=D['classes']['light'];assert q['independentBandQualified']==[False,True,True]
root=p/'north-context-1016/active-day-1104/original-granite-1336/material-1338';T=json.load(open(root/'material-1338-public.json'))['materials']['light'];f=root/T['file'];im=np.asarray(Image.open(f).convert('RGB'),'f4')/255;h,w=im.shape[:2];sx,sy=T['tileExtentM'];step=.005;N=64;X,Y=np.meshgrid(np.arange(N,dtype='f4')*step-(N-1)*step/2,np.arange(N,dtype='f4')*step-(N-1)*step/2);rng=np.random.default_rng(1449);luma=np.maximum(2*(im@np.asarray([.2126,.7152,.0722],'f4')),.08);L=np.log(luma);smooth=[L]+[gaussian_filter(L,(s*h/sy,s*w/sx),mode='wrap')for s in (.0075,.020,.050)];B=np.array([smooth[1]-smooth[2],smooth[2]-smooth[3]]);sample=[(float(rng.uniform(0,w)),float(rng.uniform(0,h))) for _ in range(100)]
def metric(v):
 res=[]
 for x,y in sample:
  z=cv2.remap(v,(x+X/sx*w).astype('f4'),(y+Y/sy*h).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);M=[z]+[cv2.GaussianBlur(z,(0,0),s/step,borderType=cv2.BORDER_REFLECT)for s in (.0075,.020,.050)];res.append([np.std((M[i]-M[i+1])[8:-8,8:-8])for i in range(3)])
 return np.median(res,axis=0)
prior=metric(L);target=np.asarray(q['fitRelativeLogBandRMS']);reserve=np.asarray(q['reserveRelativeLogBandRMS']);# Fit only independently qualified medium/coarse, regularize coefficient.
def residual(x):
 v=L+(x[0]-1)*B[0]+(x[1]-1)*B[1];r=metric(v);return np.r_[(r[1:]-target[1:])/np.maximum(target[1:],.002),.03*(x-1)]
fit=least_squares(residual,[.8,1.8],bounds=([.35,.65],[1.60,2.60]),max_nfev=16);delta=(fit.x[0]-1)*B[0]+(fit.x[1]-1)*B[1];delta=np.clip(delta,-.16,.16);g=np.exp(delta);g/=np.median(g);new=np.clip(im*g[...,None],.025,.98);Image.fromarray(np.uint8(new*255+.5)).save(o/'light-relative-1449-private.png');decoded=np.asarray(Image.open(o/'light-relative-1449-private.png').convert('RGB'),'f4')/255;z=np.log(np.maximum(2*(decoded@np.asarray([.2126,.7152,.0722],'f4')),.08));after=metric(z);baseerr=abs(prior[1:]-reserve[1:]);aftererr=abs(after[1:]-reserve[1:]);qual=bool(np.all(aftererr<baseerr) and abs(after[0]-prior[0])<.025)
rep={'fitBandScaleMediumCoarse':fit.x.tolist(),'textureMetricM':[sx,sy],'existingMetricBandRMS':prior.tolist(),'candidateMetricBandRMS':after.tolist(),'reservedSourceMetricBandRMS':reserve.tolist(),'qualifiedBandRelativeErrorReductionPct':(100*(1-aftererr/np.maximum(baseerr,.0001))).tolist(),'qualifiedLightTextureCandidate':qual,'fineBandChange':float(after[0]-prior[0]),'sourceTextureSHA256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest(),'candidateTextureSHA256':hashlib.file_digest((o/'light-relative-1449-private.png').open('rb'),'sha256').hexdigest(),'limits':'Actual source-native relative texture modified by bounded periodic physical scale filter. Separate TRAIN-role source camera reserve spectrum only; not photographic material correctness, no dark or absolute color changes. Actual route tests required.'};(o/'grain-candidate-1449-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
