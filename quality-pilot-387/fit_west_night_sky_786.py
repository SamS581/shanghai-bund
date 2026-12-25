"""Broadband night sky from source-only unobstructed west sky in one licensed
2024 photograph, blended with prior observed east haze. Smooth atmospheric
analogue, not simultaneous calibrated photometry. No buildings/people in sky."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'night-west-783';a=json.load(open(d/'camera-784-private.json'));R=np.array(a['R']);K=np.array(a['K']);src=np.asarray(Image.open(d/'lloyd-tudor-2024.jpg').convert('RGB').resize((1500,1000)),dtype='f4')/255.
# Upper unobstructed sky polygon, plus separated gaps. All are far above
# the roof/crown silhouette. Keep source away from streetlight bloom.
Y,X=np.mgrid[:1000:3,:1500:3];mask=(Y<245)|((X>390)&(X<930)&(Y<400))|((X>1220)&(X<1320)&(Y<390))|((X<210)&(Y<370))
u=(X[mask]+.5)*5936/1500-.5;v=(Y[mask]+.5)*3957/1000-.5;ray=np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)],-1)@R;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);az=np.arctan2(ray[:,0],-ray[:,2])%(2*np.pi);el=np.arcsin(ray[:,1]);mid=float(np.arctan2(R[2,0],-R[2,2])%(2*np.pi));delta=(az-mid+np.pi)%(2*np.pi)-np.pi
rgb=src[Y[mask],X[mask]];sel=(el>.025)&(rgb.max(1)<.35);delta,el,rgb=delta[sel],el[sel],rgb[sel]
# Low-order fit in limited view. Hold back checkerboard sky blocks to verify
# smooth behavior independently of fitting; this is not a photo holdout.
tr=((np.floor(delta/.035)+np.floor(el/.035))%4)!=0
def design(a,e):return np.stack([np.ones_like(e),a,e,a*e,a*a,e*e],-1)
B=design(delta,el);coeff=np.linalg.lstsq(B[tr],rgb[tr],rcond=None)[0];err=float(abs(B[~tr]@coeff-rgb[~tr]).mean())
H,W=384,768;yy,xx=np.mgrid[:H,:W];AZ=(xx+.5)/W*2*np.pi;EL=(.5-(yy+.5)/H)*np.pi;D=(AZ-mid+np.pi)%(2*np.pi)-np.pi
# Clamped broad directional and elevation extrapolation. Beyond observed
# azimuth, gradually suppress direction dependence; zenith gently darkens.
de=np.clip(D,delta.min(),delta.max());ee=np.clip(EL,el.min(),el.max());pred=np.clip(design(de,ee)@coeff,.015,.18);pred*=np.exp(-np.maximum(EL-el.max(),0)*.7)[...,None]
base=np.asarray(Image.open('release382/Full-scene/night-sky-haze-365.png').convert('RGB').resize((W,H)),dtype='f4')/255.
# Previously verified east haze uses source-space azimuth. West fit only in
# west sector; smoothly blend over unsupported angular intervals.
w=np.exp(-.5*(D/.75)**2);w=np.where(EL>=0,w,w*np.exp(EL*5))
img=base*(1-w[...,None])+pred*w[...,None];img=gaussian_filter(img,sigma=(1.0,2,0),mode=('nearest','wrap','nearest'))
Image.fromarray(np.uint8(np.clip(img*255+.5,0,255))).save(d/'night-sky-west-786.png')
rep={'source':'Lloyd Tudor 2024 CC BY-SA4.0, separately calibrated 784; existing previous east night sky haze 365','trainingSkySamples':int(tr.sum()),'reservedSkySamples':int((~tr).sum()),'reservedBlockMAE':err,'supportedAzimuthSpanDeg':float(np.rad2deg(delta.max()-delta.min())),'supportedElevationDeg':[float(np.rad2deg(el.min())),float(np.rad2deg(el.max()))],'westViewAzimuthDeg':float(np.rad2deg(mid)),'limits':'Source exposures/dates differ, directional haze extrapolated smoothly outside actual sky samples; not photometrically calibrated or true contemporaneous atmosphere. No scene image in sky. Actual matched render required.'};(d/'night-sky-786-public.json').write_text(json.dumps(rep,indent=2));print(rep)
