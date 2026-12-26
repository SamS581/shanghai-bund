"""Night sky appearance from the previously used 2026 wide #3 training
photograph. Its structural pose fit was rejected, so use its approximate
angular direction only for low-frequency haze; no photo or silhouettes
projected. #4 is an exposure-state cross-check, not a test holdout. All
three new independent modern photos stay entirely out of fitting."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'modern-west-night-1187';src=p/'night-new-960';base=np.asarray(Image.open(p/'night-west-783/night-sky-west-786.png').convert('RGB'),dtype='f4')/255
q=json.load(open(src/'wide-pose-966-public.json'));R=np.asarray(q['rotationWorldToCamera']);W0,H0=q['size'];f=q['focalPx'];A=np.asarray(Image.open(src/'dvtor-2026-3.jpg').convert('RGB').resize((W0,H0)),dtype='f4')/255
y,x=np.mgrid[:H0:3,:W0:3];u=x/W0;v=y/H0
# Conservative manually identified clear sky from wide frame; avoid flagpoles,
# rooftop crowns and lens flare. At 1200 width top ~75 px is clear except edges.
M=(u>.035)&(u<.965)&((v<.134)|((u>.23)&(u<.49)&(v<.31))|((u>.68)&(u<.82)&(v<.24)))
rays=np.stack([(x+.5-W0/2)/f,(y+.5-H0/2)/f,np.ones_like(x)],axis=-1)@R;rays/=np.linalg.norm(rays,axis=-1,keepdims=True);az=np.arctan2(rays[...,0],-rays[...,2])%(2*np.pi);el=np.arcsin(rays[...,1]);center=float(np.arctan2(R[2,0],-R[2,2])%(2*np.pi));dia=(az-center+np.pi)%(2*np.pi)-np.pi
rgb=A[y,x];M&=(el>.008)&(rgb.max(-1)<.55)&(rgb.min(-1)>.09)&(np.ptp(rgb,axis=-1)<.14);rgb=rgb[M];a=dia[M];e=el[M]
# Robust, low-frequency angular fit. Checkerboard withheld blocks in the
# same training image only diagnose shape, not independent camera quality.
tr=((np.floor(a/.035)+np.floor(e/.025))%4)!=0
def basis(a,e):return np.stack([np.ones_like(e),a,e,a*e,a*a,e*e],axis=-1)
B=basis(a,e);coef=np.linalg.lstsq(B[tr],rgb[tr],rcond=None)[0]
for _ in range(3):
 err=np.abs(B[tr]@coef-rgb[tr]).mean(-1);w=1/np.maximum(1,err/.025);coef=np.linalg.lstsq(B[tr]*w[:,None],rgb[tr]*w[:,None],rcond=None)[0]
H,W=base.shape[:2];yy,xx=np.mgrid[:H,:W];AZ=(xx+.5)/W*2*np.pi;EL=(.5-(yy+.5)/H)*np.pi;D=(AZ-center+np.pi)%(2*np.pi)-np.pi
pred=np.clip(basis(np.clip(D,a.min(),a.max()),np.clip(EL,e.min(),e.max()))@coef,.05,.42)
pred*=np.exp(-np.maximum(EL-e.max(),0)*1.1)[...,None]
# Broad western sector, independent of user viewpoint, not source camera
# switch. Exposure uncertain: source #4 is significantly darker; use 82%
# of the wide source's sRGB as a documented conservative authored state.
west=(AZ-np.deg2rad(270)+np.pi)%(2*np.pi)-np.pi
w=np.exp(-.5*(west/np.deg2rad(62))**4)*np.exp(-np.maximum(-EL,0)*8)
img=base*(1-w[...,None])+pred*.82*w[...,None];img=gaussian_filter(img,(1,1.8,0),mode=('nearest','wrap','nearest'));img=np.clip(img,0,1)
Image.fromarray(np.uint8(np.rint(img*255))).save(d/'night-sky-west-1194.png')
# Source #4 exposure evidence. Upper central crop is clear sky, excludes flags.
a4=np.asarray(Image.open(src/'dvtor-2026-4.jpg').convert('RGB').resize((1200,877)),dtype='f4')/255;cross=a4[:60,70:1100].reshape(-1,3)
r={'trainingSource':'https://commons.wikimedia.org/wiki/File:Shanghai_Bund_at_night_20260417_(3).jpg','trainingLicense':'CC0','trainingSkySamples':int(tr.sum()),'samePhotoReservedBlockSamples':int((~tr).sum()),'samePhotoBlockMAE':float(np.abs(B[~tr]@coef-rgb[~tr]).mean()),'approxTrainingBearingDeg':float(np.rad2deg(center)),'trainingMedianRGB':np.median(rgb,0).tolist(),'trainingElevationRangeDeg':np.rad2deg([e.min(),e.max()]).tolist(),'separatePreviouslyUsedSource4SkyMedianRGB':np.median(cross,0).tolist(),'stateExposureFactor':.82,'limits':'Source #3 prior geometry pose failed full structural validation; angular orientation only for smooth haze. No absolute radiance calibration, #4 demonstrates exposure-state variability. World-fixed broad western haze, no pixels of skyline or camera-dependent photo. New 2026 west00/01/02 entire photos withheld.'}
(d/'night-sky-west-1194-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
proof=Image.new('RGB',(1000,520),'#222');dr=ImageDraw.Draw(proof);srcimg=Image.fromarray(np.uint8(A*255));srcimg.thumbnail((500,250));proof.paste(srcimg,(0,24));dr.text((3,3),'2026 previously used sky training source',fill='white')
for j,(label,img2) in enumerate([('Earlier sky',base),('Candidate broad haze',img)]):
 tile=Image.fromarray(np.uint8(np.clip(img2*255,0,255))).resize((500,250));proof.paste(tile,(500,10+j*255));dr.text((503,j*255+10),label,fill='white',stroke_width=1,stroke_fill='black')
dr.rectangle((7,310,242,390),fill=tuple(np.uint8(np.median(rgb,0)*255)));dr.rectangle((250,310,485,390),fill=tuple(np.uint8(np.median(cross,0)*255)));dr.text((7,395),'Wide training #3',fill='white');dr.text((250,395),'Different capture #4',fill='white');proof.save(d/'night-sky-west-1194-proof-private.jpg',quality=94)
