"""Test fixed two-lobe camera/eye optical PSF on actual linear HDR Cycles
radiance, without reconstructing image pixels or changing world geometry.

Training images establish approximate spatial scale only (exposure and
background are unknown). Freeze scatter fraction and two Gaussian widths
before processing full-image independent reserves. This is an optional
display effect, not evidence of improved geometric reconstruction."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,binary_dilation
p=Path('quality-pilot-387');src=p/'north-context-mapillary-1214/lot91-1227';d=p/'lot91-1235-actual';o=p/'optical-scatter-1254';o.mkdir(exist_ok=True)
# Known visible lamp cores on six training views only. Source crop 800x600.
centers=[('train--189',264,550),('train--145',273,550),('train--91',498,550),('train--21',110,550),('train-59',160,540),('train-250',737,520)]
profiles=[]
for k,x,y in centers:
 a=np.asarray(Image.open(src/(k+'-private.png')).convert('RGB'),'f4')/255;H,W=a.shape[:2];M=((a[...,0]>.95)&(a[...,1]>.95)&(a[...,2]>.45)).astype('u1');n,L,st,ctr=cv2.connectedComponentsWithStats(M,connectivity=8);ix=L[y,x];assert ix>0
 l,t,w,h,num=st[ix];top=max(0,t);c=int(round(ctr[ix,0]));assert h>5
 # Warm chroma immediately above light rim versus distant local background.
 # Adjacent building lights may contaminate; report as observational proxy.
 half=max(2,min(w//5,10));a0=a[max(0,top-40):max(0,top-25),max(0,c-half):min(W,c+half+1)]
 bg=float(np.median(a0[...,0]-a0[...,2])) if a0.size else 0.
 vals=[]
 for delta in [2,4,6,9,12,18,24]:
  b=a[max(0,top-delta-1):max(0,top-delta+2),max(0,c-half):min(W,c+half+1)]
  vals.append(None if not b.size else float(np.median(b[...,0]-b[...,2])-bg))
 profiles.append({'case':k,'coreBBox':[int(l),int(t),int(w),int(h)],'offsetPx':[2,4,6,9,12,18,24],'warmChromaAboveLocalBackground':vals,'limits':'Unknown source exposure and urban background; spatial proxy only.'})
# Freeze a conservative optical model before independent renders. All
# radiance is nonnegative, and each Gaussian is normalized. DC preserved.
params={'fraction':.14,'narrowSigmaAt800':2.3,'wideSigmaAt800':8.5,'narrowShare':.55,'thresholdLinear':.80,'model':'linear highlight scattering with normalized two-lobe PSF; reflect boundary'}
(o/'training-source-1254-public.json').write_text(json.dumps({'sourceProfiles':profiles,'frozenParameters':params,'scope':'Source-supported approximate glow scale, not measured camera lens calibration.'},indent=2))
def loadpf(f):
 with f.open('rb') as u:
  assert u.readline().strip()==b'PF';w,h=map(int,u.readline().split());s=float(u.readline());a=np.frombuffer(u.read(),dtype='<f4' if s<0 else '>f4').reshape(h,w,3)
 return np.flipud(a.copy())
def display(a):
 a=np.clip(a,0,1);return np.clip(np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055),0,1)
def filt(a):
 w=a.shape[1];v=np.maximum(a-params['thresholdLinear'],0);b=gaussian_filter(v,(params['narrowSigmaAt800']*w/800,params['narrowSigmaAt800']*w/800,0))*params['narrowShare']+gaussian_filter(v,(params['wideSigmaAt800']*w/800,params['wideSigmaAt800']*w/800,0))*(1-params['narrowShare']);return np.maximum(a+params['fraction']*(b-v),0)
rows=[];proof=[]
for k in ['holdout--160','holdout--83','holdout-121','walk-dusk']:
 a=loadpf(d/(k+'-lot91')/'denoised.pfm');b=filt(a);I=display(a);J=display(b);assert np.isfinite(J).all();W=a.shape[1];core=(a.mean(2)>1.4)&(a[...,0]>a[...,2]*1.3);band=binary_dilation(core,iterations=max(4,int(W/800*16)))&~core
 im=Image.fromarray(np.uint8(J*255+.5));im.save(o/(k+'-optical.png'));row={'case':k,'brightWarmCorePixels':int(core.sum()),'fixedHaloPixels':int(band.sum()),'relativeEnergyChange':float((b.sum()-a.sum())/a.sum()),'meanDisplayChange':float(np.abs(I-J).mean())}
 photo=src/(k+'-private.png')
 if photo.exists():
  ref=np.asarray(Image.open(photo).convert('RGB'),'f4')/255
  for name,M in [('brightCore',core),('haloRegion',band),('wholeFrame',np.ones(core.shape,bool))]:
   if M.any():
    z=[float(np.abs(v[M]-ref[M]).mean()) for v in [I,J]];row[name]={'baseMAE':z[0],'opticalMAE':z[1],'relativeImprovementPct':100*(1-z[1]/max(z[0],1e-7))}
  ims=[Image.fromarray(np.uint8(ref*255+.5)),Image.fromarray(np.uint8(I*255+.5)),im]
 else:ims=[Image.fromarray(np.uint8(I*255+.5)),im]
 plate=Image.new('RGB',(1200,335),'#222');dr=ImageDraw.Draw(plate)
 for i,v in enumerate(ims):
  v=v.copy();v.thumbnail((400,312));plate.paste(v,(400*i,0));dr.text((400*i+4,315),k+' | '+(['source','actual HDR base','actual HDR optical'][i] if len(ims)==3 else ['walking actual base','walking optical'][i]),fill='white')
 proof.append(plate);rows.append(row)
plate=Image.new('RGB',(1200,len(proof)*335),'#222')
for i,q in enumerate(proof):plate.paste(q,(0,i*335))
plate.save(o/'comparison-1254-private.jpg',quality=94)
(o/'evaluation-1254-public.json').write_text(json.dumps({'frozenParameters':params,'rows':rows,'limits':'Actual scene-linear HDR frames and fixed highlight PSF; no holdout image used to derive effect. Not yet part of runtime renderer. Walking view has no matched photo.'},indent=2));print(rows)
