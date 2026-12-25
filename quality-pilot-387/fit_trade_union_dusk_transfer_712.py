"""Fit source-derived day-to-dusk color transfer of the measured front.
Use only the real rectified training references with mutually observed
stone pixels. This is inferred appearance at gaps, not actual dusk capture."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
p=Path('quality-pilot-387/trade-union-front-689');m=json.load(open(p/'front-clean-696-private.json'));m2=json.load(open(p/'day-night-699-private.json'))['day']
D=np.asarray(Image.open(p/'day-front-699-rgba.png').convert('RGBA'),dtype='f4')/255;A=np.asarray(Image.open(p/'front-clean-696-rgba.png').convert('RGBA'),dtype='f4')/255
H,W=A.shape[:2];n0,n1=m['alongRangeM'];y0,y1=m['heightRangeM'];n,d=np.meshgrid(np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5);u=(n-m2['alongRangeM'][0])/(m2['alongRangeM'][1]-m2['alongRangeM'][0])*D.shape[1]-.5;v=(m2['heightRangeM'][1]-d)/(m2['heightRangeM'][1]-m2['heightRangeM'][0])*D.shape[0]-.5
B=cv2.remap(D,u.astype('f4'),v.astype('f4'),cv2.INTER_CUBIC);x=cv2.GaussianBlur(B[:,:,:3],(0,0),2);y=cv2.GaussianBlur(A[:,:,:3],(0,0),2)
good=(A[:,:,3]>.95)&(B[:,:,3]>.95)&(d>10)&(d<19.5)
# Stable stone pixels, exclude glass, sky, lamps, and high gradient boundaries.
gx=np.linalg.norm(x-np.roll(x,1,axis=1),axis=-1)+np.linalg.norm(x-np.roll(x,1,axis=0),axis=-1)
s=good&(x.mean(-1)>.28)&(y.mean(-1)>.22)&(x.mean(-1)<.80)&(y.mean(-1)<.75)&(gx<.055)&((y.max(-1)-y.min(-1))<.28)
idx=np.stack(np.where(s),axis=-1);rng=np.random.default_rng(712);sel=idx[rng.permutation(len(idx))[:30000]];X=x[sel[:,0],sel[:,1]];Y=y[sel[:,0],sel[:,1]]
params=[]
for i in range(3):
 a=least_squares(lambda z:z[0]*X[:,i]+z[1]-Y[:,i],[.8,0],bounds=([.2,-.15],[1.5,.25]),loss='soft_l1',f_scale=.035).x;params.append(a.tolist())
# Dark window regions get a separate mean luminance attenuation rather than
# the affine stone offset, preserving black frame contrast.
glass=good&(x.mean(-1)<.25)&(y.mean(-1)<.30);rat=float(np.clip(np.median(y[glass].mean(-1)/np.maximum(x[glass].mean(-1),.045)),.45,1.2))
P=np.array(params);rgb=np.clip(D[:,:,:3]*P[:,0]+P[:,1],0,1);dark=np.clip((.30-D[:,:,:3].mean(-1))/.13,0,1)[...,None];rgb=rgb*(1-dark)+D[:,:,:3]*rat*dark
out=np.concatenate([rgb,D[:,:,3:]],-1);Image.fromarray((out*255).astype('u1'),'RGBA').save(p/'inferred-dusk-transfer-712-rgba.png')
rep={'stoneTrainingPixels':len(sel),'stoneAffineRGB':params,'glassRatio':rat,'stoneSourceMedianBeforeMAE':float(np.median(abs(X-Y))),'stoneSourceMedianAfterMAE':float(np.median(abs(X*P[:,0]+P[:,1]-Y))),'limits':'Source color transfer only for missing actual dusk texels; no whole-photo heldout colors. Night source unchanged.'}
(p/'dusk-transfer-712-public.json').write_text(json.dumps(rep,indent=2));print(rep)
