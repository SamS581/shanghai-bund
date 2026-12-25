"""Fit metric dark paving band direction/centres from actual native route
training ground anchor 1149, independent spatial patches reserved. No public
day reserve colors. Non-periodic band widths from source profile rather
than forcing one repeating phase. This is surface material geometry, not
a reconstruction of unseen surfaces.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter,gaussian_filter1d,label
p=Path('quality-pilot-387');d=p/'public-day-ground-1146';out=d/'native-anchor-1149';r=json.load(open(d/'report-1146-public.json'));step=r['gridM'];x0,z0,_,_=r['boundsXZ'];im=np.asarray(Image.open(out/'native-anchor-1149-private.png').convert('RGBA'),dtype='f4')/255;H,W=im.shape[:2];X,Z=np.meshgrid(x0+(np.arange(W)+.5)*step,z0+(np.arange(H)+.5)*step);gray=im[...,:3]@np.array([.2126,.7152,.0722]);valid=(im[...,3]>.9)&(X>8)&(X<21)&(Z>99)&(Z<123)&((im[...,:3].max(2)-im[...,:3].min(2))<.17)&(gray>.15)&(gray<.75)
# Remove broad lighting gradient without erasing metre-scale dark bands.
sm=gaussian_filter(gray*valid,90)/np.maximum(gaussian_filter(valid.astype('f4'),90),1e-5);signal=np.clip(gray-sm,-.22,.22)
# Alternating 1.5m cross longitudinal strips reserved (not independent photos).
train=valid&((np.floor((X-8)/1.5)%3)!=1);reserve=valid&~train
def profile(s,mask):
 q=Z-s*X;lo=96.;hi=132.;bs=.075;B=int((hi-lo)/bs)+1;i=np.clip(((q[mask]-lo)/bs).astype('i4'),0,B-1);j=np.bincount(i,minlength=B);mean=np.bincount(i,weights=signal[mask],minlength=B)/np.maximum(j,1);weight=gaussian_filter1d(j.astype(float),1.5);smooth=gaussian_filter1d(mean*j,1.5)/np.maximum(weight,1);return lo+(np.arange(B)+.5)*bs,smooth,weight
fits=[]
for s in np.linspace(-.34,.04,97):
 x,y,w=profile(s,train);good=w>80;score=float(np.sqrt(np.average(y[good]**2,weights=w[good]))) if good.any() else 0;fits.append((score,float(s)))
_,s=max(fits);x,y,w=profile(s,train);xr,yr,wr=profile(s,reserve);mask=(y<-.025)&(w>80);labels,n=label(mask);bands=[]
for j in range(1,n+1):
 z=x[labels==j];width=(z.max()-z.min()+.075)
 if width<.27 or width>2.8:continue
 mid=(z.min()+z.max())/2;dark=(abs(Z-s*X-mid)<width/2)&reserve;around=(abs(Z-s*X-mid)>width/2+.13)&(abs(Z-s*X-mid)<width/2+1.0)&reserve
 if dark.sum()<100 or around.sum()<100:continue
 contrast=float(gray[around].mean()-gray[dark].mean());bands.append({'centerPhaseZMinusSlopeXM':float(mid),'widthM':float(width),'reservedDarkSamples':int(dark.sum()),'reservedContrast':contrast,'qualified':contrast>.035})
old=json.load(open(p/'paving-patterns.json'));prior=next(q for q in old['tiles'] if q['tile']=='tile-08');q=Z-prior['slopeDzDx']*X;oldDark=(np.abs((q/prior['pitchM']-prior['phaseCenter']+.5)%1-.5)<prior['bandWidthFraction']*.5);newDark=np.zeros((H,W),bool)
for b in bands:
 if b['qualified']:newDark|=abs(Z-s*X-b['centerPhaseZMinusSlopeXM'])<b['widthM']/2
def metric(mask):
 dark=reserve&mask;light=reserve&~mask;return {'darkSamples':int(dark.sum()),'lightSamples':int(light.sum()),'meanDarkRGBGray':float(gray[dark].mean()) if dark.any() else None,'meanLightRGBGray':float(gray[light].mean()) if light.any() else None,'darkLightContrast':float(gray[light].mean()-gray[dark].mean()) if dark.any() and light.any() else None}
A=np.uint8(im[...,:3]*255);images=[]
for desc,mask in [('Prior periodic stripe',oldDark),('Actual native band fit',newDark)]:
 im2=A.copy();im2[mask&valid]=np.uint8(im2[mask&valid]*.55+np.array([40,220,220])*.45);im2[~valid]=0;images.append(im2)
proof=Image.new('RGB',(840*2,H),'#222');D=ImageDraw.Draw(proof)
for i,(im2,lab) in enumerate(zip(images,['Prior periodic model','New fitted nonperiodic bands'])):proof.paste(Image.fromarray(im2),(W*i,0));D.text((W*i+4,5),lab,fill='white')
proof.thumbnail((1100,1100));proof.save(out/'stripe-1150-proof-private.jpg',quality=94)
# Independent extension strips beyond fit x bound; use original color and
# semantic confidence, no refitting. Evidence supports x up to 25m strongly.
wide=(im[...,3]>.9)&(Z>103.35)&(Z<123)&(gray>.15)&(gray<.75)&((im[...,:3].max(2)-im[...,:3].min(2))<.17)
extension=[]
for lo,hi in [(21,23),(23,25),(25,27)]:
 v=wide&(X>lo)&(X<hi)
 def contrast(q):
  return float(gray[v&~q].mean()-gray[v&q].mean())
 extension.append({'xRangeM':[lo,hi],'samples':int(v.sum()),'priorContrast':contrast(oldDark),'candidateContrast':contrast(newDark)})
rep={'areaBoundsXZ':[8,99,21,123],'priorTile':prior,'selectedSlopeDzDx':s,'trainingProfileScore':max(fits)[0],'bands':bands,'qualifiedBands':sum(b['qualified'] for b in bands),'extensionStrips':extension,'priorReserved':metric(oldDark),'candidateReserved':metric(newDark),'trainingPixels':int(train.sum()),'reservedPixels':int(reserve.sum()),'limits':'Actual 2026 native route training ground orthorectification, dark band fit to x=8–21/z=99–123 only, reserved disjoint spatial strips not independent source camera checks. Lamp lighting/semantic noise may affect color and widths. Do not replace whole-tile stripe pattern before actual translated day/dusk comparison.'};(out/'stripe-1150-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
