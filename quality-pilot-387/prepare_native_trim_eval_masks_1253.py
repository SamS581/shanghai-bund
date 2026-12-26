"""Audit low-res panorama segmentation in the northern skyline using native
sky radiance and local texture. Frozen street-derived roof candidate 1218,
no geometry fit here. Color model learned from unambiguous native source sky
only, independently for each image. Report semantic conflicts as diagnostics."""
from pathlib import Path
import numpy as np,json,cv2
from scipy.ndimage import minimum_filter,maximum_filter,uniform_filter,gaussian_filter
from PIL import Image,ImageDraw
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0].replace('height-trial.in','native-sky-1253.in').replace('height-trial.out','native-sky-1253.out'),'1200 shared training/raster','exec'))
street=json.load(open(d/'street-roof-1218-private.json'));current.update({int(k):v for k,v in street.items()});cand=json.load(open(d/'native-surface-trim-1239-private.json'));i=101;A=raster(current,Q);B=raster({**current,i:cand[str(i)]},Q);rows=[];proof=Image.new('RGB',(1500,350*len(Q)),'#222');dr=ImageDraw.Draw(proof)
for j,q in enumerate(Q):
 k=q['name'];im=np.array(Image.open(base/(k+'-private.png')).convert('RGB'),'f4')/255;H,W=im.shape[:2];Y,X=np.mgrid[:H,:W];x=(X-W/2)/(W*.5);y=Y/H;sky,bld=maps[k]
 # Native sky samples from open upper field. Fit smooth quadratic spatial sky
 # color to eroded semantic sky pixels, exclude roof edges, high luminance
 # variation, and below-horizon samples. No photo-to-model RGB fitting.
 mean=uniform_filter(im,size=(7,7,1));sd=np.sqrt(np.maximum(uniform_filter(im*im,size=(7,7,1))-mean*mean,0)).mean(2)
 F=np.stack([np.ones_like(x),x,y,x*y,x*x,y*y],-1)
 valid=minimum_filter(sky.astype('u1'),size=13)>0;valid&=(y<.67)&(sd<.018)
 v=F[valid];a=im[valid];assert len(a)>1500
 coef=np.linalg.lstsq(v[::4],a[::4],rcond=None)[0]
 for _ in range(3):
  e=np.abs(v@coef-a).mean(1);ok=e<max(.009,np.percentile(e,70)*2.0);coef=np.linalg.lstsq(v[ok][::3],a[ok][::3],rcond=None)[0]
 pred=F@coef;err=np.abs(pred-im).mean(2);fiterr=np.abs(v@coef-a).mean(1);th=max(.012,min(.025,float(np.percentile(fiterr,90)*2.5)))
 # Radiance-consistent pixels and spatial neighbor support. Color-only
 # classification is conservative and reported alongside original labels.
 native=(err<th)&(sd<.012)&(y<.67);native=minimum_filter(native.astype('u1'),size=3)>0
 conflict=bld&native;trueB=bld&~(maximum_filter(native.astype('u1'),size=3)>0)
 union=(A[k]==i)|(B[k]==i);prior=A[k]>=0;new=B[k]>=0
 # Report native conflict and true region separately rather than
 # automatically redefining all building pixels.
 z={'case':k,'role':q['role'],'trainSkyFitMAE':float(fiterr.mean()),'threshold':th,'targetSemanticSkyBefore':int((sky&union&prior).sum()),'targetSemanticSkyAfter':int((sky&union&new).sum()),'targetNativeSkyBefore':int((native&union&prior).sum()),'targetNativeSkyAfter':int((native&union&new).sum()),'semanticBuildingLost':int((bld&union&prior&~new).sum()),'semanticBuildingLostNativeSkyConflict':int((conflict&union&prior&~new).sum()),'conservativeNonSkyBuildingLost':int((trueB&union&prior&~new).sum())}
 rows.append(z);
 if q['role']=='holdout':
  np.savez_compressed(d/(k+'-fixed-1253-mask.npz'),target=union,nativeSky=native,conservativeNonSky=trueB)
 x0=im.copy();mask=union&prior&~new
 a0=(im*255).astype('u1');a1=a0.copy();a2=a0.copy();red=sky&mask;cyan=bld&mask;green=native&mask;remain=trueB&mask
 a1[red]=np.uint8(.2*a1[red]+.8*np.array([255,20,30]));a1[cyan]=np.uint8(.2*a1[cyan]+.8*np.array([0,230,255]))
 a2[green]=np.uint8(.2*a2[green]+.8*np.array([70,255,50]));a2[remain]=np.uint8(.2*a2[remain]+.8*np.array([255,135,20]))
 for n,v0 in enumerate((a0,a1,a2)):
  pic=Image.fromarray(v0);pic.thumbnail((500,330));proof.paste(pic,(n*500,j*350));dr.text((3+n*500,330+j*350),k+' | '+['source','semantic red sky / cyan building','native green sky / orange non-sky'][n],fill='white')
 print(z,flush=True)
(d/'native-sky-1253-public.json').write_text(json.dumps({'candidate':'1239 frozen native sky surface trim; no holdout fit','rows':rows,'limits':'Native sky appearance is a conservative diagnostic, not ground truth: surfaces similar to sky may be classified incorrectly. Manual source checks needed. Existing semantic conflict is explicitly disclosed.'},indent=2));proof.save(d/'native-sky-1253-proof-private.jpg',quality=94)
