"""Fit source-visible dark paving bands as continuous geometric texture
stripes instead of blurry multi-view edge blending. Use training-only
pavement atlases, corroborated masks and robust rowwise center fitting.
Keep local stone color/grain; no independent photo used in fitting."""
import numpy as np,json,warnings
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,gaussian_filter1d,median_filter
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));length=D['stationEnd']-D['stationStart']
def load(stem):
 rgb=np.array(Image.open(R/f'original-corridor-third-{stem}-source-atlas-private.jpg').convert('RGB'),float)/255
 m=np.array(Image.open(R/f'original-corridor-third-{stem}-source-mask-private.png'),float)/255>.42
 return rgb,m
A,Ma=load('refined-deck');B,Mb=load('landward-extension');H,W=A.shape[:2];Hb=B.shape[0];assert B.shape[1]==W
lum=A.mean(2);withhold=np.arange(H)%4==0
# Source edges sometimes curve across the camera corridor; fit rows separately.
with warnings.catch_warnings():
 warnings.simplefilter('ignore');line=np.nanmedian(np.where(Ma[H//4:3*H//4],lum[H//4:3*H//4],np.nan),axis=0)
ok=np.isfinite(line);line=np.interp(np.arange(W),np.flatnonzero(ok),line[ok]);smooth=gaussian_filter1d(line,2.2);bg=median_filter(smooth,size=81);peaks,_=find_peaks(bg-smooth,prominence=.032,distance=40)
def band_samples(rgb,m,start,span,window=35):
 h,w=rgb.shape[:2];L=rgb.mean(2);samples=[]
 for row in range(4,h-4,6):
  c0=start+span*(row/h-.5);l=max(2,int(c0-window));r=min(w-2,int(c0+window));y=L[row-2:row+3,l:r];q=m[row-2:row+3,l:r]
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');p=np.nanmedian(np.where(q,y,np.nan),axis=0)
  valid=np.isfinite(p)
  if valid.sum()<.65*len(p):continue
  p=np.interp(np.arange(len(p)),np.flatnonzero(valid),p[valid]);p=gaussian_filter1d(p,1.0);idx=int(np.argmin(p));base=np.percentile(p,75);delta=base-p[idx]
  if idx<2 or idx>len(p)-3 or delta<.047:continue
  threshold=p[idx]+.5*delta;lo=idx;hi=idx
  while lo>0 and p[lo-1]<threshold:lo-=1
  while hi<len(p)-1 and p[hi+1]<threshold:hi+=1
  width=hi-lo+1
  if 3<=width<=35:samples.append([row,(lo+hi)*.5+l,width,float(delta)])
 return np.asarray(samples)
bands=[]
for x in peaks:
 pts=band_samples(A,Ma,x,0,34)
 if len(pts)<17:continue
 y=pts[:,0]/(H-1);z=pts[:,1];train=(pts[:,0].astype(int)%12)<6
 if train.sum()<5 or (~train).sum()<5:train=np.arange(len(pts))%3!=0
 p=np.polyfit(y[train],z[train],1);res=least_squares(lambda c:np.polyval(c,y[train])-z[train],p,loss='soft_l1',f_scale=2).x
 error=abs(np.polyval(res,y[~train])-z[~train]);good=abs(np.polyval(res,y)-z)<6
 if good.sum()<14 or np.median(error)>6:continue
 width=float(np.clip(np.median(pts[good,2]),4,27));end=float(np.polyval(res,1.));s2=band_samples(B,Mb,end,0,32)
 if len(s2)>=5:
  yy=s2[:,0]/(Hb-1);zz=s2[:,1];slope=float(np.clip(np.median((zz-end)/np.maximum(.18,yy)),-38,38));extRes=float(np.median(abs(end+slope*yy-zz)))
  if extRes>10:slope=0.
 else:slope=0.;extRes=None
 bands.append(dict(deckCenter=res.tolist(),widthPx=width,extensionStartPx=end,extensionDeltaPx=slope,validationMedianPx=float(np.median(error)),observedRows=len(pts),extensionRows=len(s2),extensionMedianPx=extRes))
assert len(bands)>=7
def correct(rgb,mask,which):
 h,w=rgb.shape[:2];out=rgb.copy();L=rgb.mean(2);residual=rgb-gaussian_filter(rgb,(1.6,2.0,0));globalLight=np.median(rgb[mask],axis=0)
 for b in bands:
  y=np.arange(h)/(h-1);x0=np.polyval(b['deckCenter'],y) if which=='deck' else b['extensionStartPx']+b['extensionDeltaPx']*y;half=b['widthPx']*.5
  for j,c in enumerate(x0):
   l=max(0,int(c-half-10));r=min(w,int(c+half+11));x=np.arange(l,r);dist=abs(x-c);q=mask[j,l:r];r0=rgb[j,l:r]
   if q.sum()<4 and which=='extension' and b['extensionRows']<5:continue
   light=q&(dist>half+4);dark=q&(dist<half*.68)
   if light.sum()>=3:lc=np.median(r0[light],axis=0)
   else:lc=globalLight
   if dark.sum()>=2:dc=np.median(r0[dark],axis=0)
   else:dc=lc*.53
   if dc.mean()>lc.mean()*.85:dc=lc*.56
   a=np.clip((half+.75-dist)/1.5,0,1);target=lc[None,:]*(1-a[:,None])+dc[None,:]*a[:,None]
   weight=.82*np.clip((half+8-dist)/4,0,1);change=target+np.clip(residual[j,l:r],-.06,.06)*.65;out[j,l:r]=np.clip(r0*(1-weight[:,None])+change*weight[:,None],0,1)
 return np.uint8(np.clip(out*255,0,255))
for which,rgb,mask,stem in [('deck',A,Ma,'refined-deck'),('extension',B,Mb,'landward-extension')]:
 im=Image.fromarray(correct(rgb,mask,which));im.save(R/f'original-corridor-third-{stem}-fitted-bands-atlas-private.jpg',quality=96,subsampling=0)
out=dict(bands=len(bands),medianWithheldTrainingRowResidualM=float(np.median([x['validationMedianPx']for x in bands])*length/W),medianWidthM=float(np.median([x['widthPx']for x in bands])*length/W),bandsWithExtensionEvidence=sum(x['extensionRows']>=5 for x in bands),limits='Stripe fits from masked training atlas rows, held-in row residual only. Material not an actual independent view improvement until rendered.')
(R/'original-corridor-third-paving-fitted-bands-private.json').write_text(json.dumps(dict(metrics=out,bands=bands),indent=2));print(out)
