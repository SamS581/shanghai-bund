"""Broad north-sector city haze estimated from an actual public night photo.
Source #8 alone fits; #7 is a separate source-sky check, not a matched
photometric camera holdout. The JPEGs differ in exposure, and their crop
intrinsics are only estimated from the visible tower extent. Preserve the
prior measured east/west sky outside this supported directional region.
No building pixels pasted into sky, no invented measurement of radiance.
"""
import numpy as np,json,math
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import brentq
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'north-night-magnolia-1132';meta=json.load(open(d/'sources-1132-public.json'))
tower=np.array([31.25111111,121.49361111]);source='https://www.wikidata.org/wiki/Q598603'
# Approximate top/base and center on 700-pixel source display copies. Base
# partly obscured; uncertainty means the output is a broad haze, not sky map
# triangulation. Outer sky rectangles are visibly clear in both photographs.
bounds={8:(75,1020,350),7:(55,900,351)}
def fitcam(idx):
 q=meta[idx-1];im=Image.open(d/q['file']).convert('RGB');w=700;h=round(im.height*w/im.width);im=im.resize((w,h));a=np.asarray(im,dtype='f4')/255
 lat,lon=q['cameraLatLon'];dy=(tower[0]-lat)*111132.;dx=(tower[1]-lon)*111320.*math.cos(math.radians(lat));dist=math.hypot(dx,dy);bearing=math.atan2(dx,dy);top,base,mid=bounds[idx];cx=w/2.;cy=h/2.;angle=math.atan2(319.5,dist)
 f=brentq(lambda f: math.atan((cy-top)/f)-math.atan((cy-base)/f)-angle,100,10000);pitch=-math.atan((cy-base)/f)
 yy,xx=np.mgrid[:h:3,:w:3];el=pitch+np.arctan((cy-yy)/f);az=bearing+np.arctan((xx-mid)/f)
 mask=((xx<w*.19)|(xx>w*.81))&(yy>h*.025)&(yy<h*.43)&(el>.025)
 # Exclude lights, possible bright structures; avoid brightest bloom.
 rgb=a[yy,xx];mask&=(rgb.max(-1)<.38)&(rgb.min(-1)>.025)
 return {'idx':idx,'a':a,'mask':mask,'az':az[mask],'el':el[mask],'rgb':rgb[mask],'bearing':bearing,'f':f,'pitch':pitch,'dist':dist,'im':im}
S=fitcam(8);R=fitcam(7);assert len(S['rgb'])>1000 and len(R['rgb'])>1000
# Smooth linear elevation curve fits actual sample variation; restrict model
# to observed elevation, taper outside. Clip extrapolation to avoid haze
# brightening above the observed range. Use conservative 75% source value
# to accommodate exposure differences; report this authored factor.
A=np.stack([np.ones_like(S['el']),S['el']],axis=-1);coef=np.linalg.lstsq(A,S['rgb'],rcond=None)[0]
def predict(el):return np.clip(np.stack([np.ones_like(el),np.clip(el,S['el'].min(),S['el'].max())],-1)@coef,.03,.25)
base=np.asarray(Image.open(p/'night-west-783/night-sky-west-786.png').convert('RGB'),dtype='f4')/255;H,W=base.shape[:2];yy,xx=np.mgrid[:H,:W];az=(xx+.5)/W*2*np.pi;el=(.5-(yy+.5)/H)*np.pi
# Broad, smoothly blended northern sector; direction #8 is close to north-
# looking Bund sightlines. A small angular support radius avoids replacing
# calibrated east/west hues. 0.75 is explicitly inferred exposure.
delta=(az-S['bearing']+np.pi)%(2*np.pi)-np.pi
weight=np.exp(-.5*(delta/math.radians(39))**2)*np.exp(-np.maximum(el-S['el'].max(),0)*2.0)*np.exp(-np.maximum(-el,0)*10)
# Only lift dimmer bands, never erase observed high urban glow.
new=np.maximum(base,predict(el)*.75);img=base*(1-weight[...,None])+new*weight[...,None];img=gaussian_filter(img,(.6,1,0),mode=('nearest','wrap','nearest'))
Image.fromarray(np.uint8(np.clip(img*255+.5,0,255))).save(d/'night-sky-north-1137.png')
def samp(arr,a,e):
 u=np.mod(np.rint(a/(2*np.pi)*W-.5).astype(int),W);v=np.clip(np.rint((.5-e/np.pi)*H-.5).astype(int),0,H-1);return arr[v,u]
rows=[]
for q in [S,R]:
 old=samp(base,q['az'],q['el']);now=samp(img,q['az'],q['el']);rows.append({'image':q['idx'],'role':'train' if q['idx']==8 else 'separate sky reserve','skySamples':len(q['rgb']),'approxBearingDeg':math.degrees(q['bearing']),'approxFocalPxAt700':q['f'],'approxPitchDeg':math.degrees(q['pitch']),'sourceMedianRGB':np.median(q['rgb'],0).tolist(),'priorMedianRGB':np.median(old,0).tolist(),'candidateMedianRGB':np.median(now,0).tolist(),'baselineSkyMAE':float(abs(old-q['rgb']).mean()),'candidateSkyMAE':float(abs(now-q['rgb']).mean()),'approxElevationRangeDeg':np.rad2deg([q['el'].min(),q['el'].max()]).tolist()})
proof=Image.new('RGB',(900,688),'#222');dr=ImageDraw.Draw(proof)
for j,q in enumerate([S,R]):
 im=q['im'].copy();im.thumbnail((220,420));proof.paste(im,(j*225,20));dr.text((j*225,2),('TRAIN' if j==0 else 'SKY RESERVE')+' #'+str(q['idx']),fill='white')
 B=np.uint8(np.median(q['rgb'],axis=0)*255);dr.rectangle((j*225,445,(j+1)*225-5,485),fill=tuple(B));dr.text((j*225,490),'Observed median sky',fill='white')
for j,(label,arr) in enumerate([('Prior panorama',base),('Candidate panorama',img)]):
 x=450;y=j*325+5;tile=Image.fromarray(np.uint8(np.clip(arr*255+.5,0,255))).resize((445,223));proof.paste(tile,(x,y+25));dr.text((x,y),label,fill='white')
proof.save(d/'north-haze-1137-proof-private.jpg',quality=94)
rep={'coordinateSource':source,'trainingImage':8,'reserveImage':7,'approximateTowerLatLon':tower.tolist(),'exposureFactorAuthored':.75,'bearingSigmaDeg':39,'rows':rows,'limits':'Approximate crop-camera fit with visible tower extent, sky-only independent image #7 from a different river position/exposure. Not a matched render, exact angular calibration or calibrated radiance. Candidate only lifts prior dim sky where source broad directional evidence applies. Actual base/candidate physical renders required.'};(d/'night-haze-1137-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
