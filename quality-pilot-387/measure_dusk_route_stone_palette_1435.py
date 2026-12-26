"""Measure actual full-route dusk source stone interior radiance, not
albedo. Use independently qualified native stripe geometry and slab
dimensions, static ground semantic masks and separated train cameras.
Quantify whether local palettes transfer across independent source
cameras better than one global palette. No whole-photo holdout read.
Physical illumination inversion and actual render gate still required.
"""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');s=p/'route-native-joints-1399';o=s/'dusk-palette-1435';o.mkdir(exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);F={q['tile']:q for q in json.load(open(s/'fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(s/'stripe-1402/route-stripes-1402-public.json'))['tiles']};A={q['tile']:q for q in json.load(open(s/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def proj(r,w,h):
 n=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])/(2*np.pi)%1)*w-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/np.maximum(n,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
rows=[];step=.045
for ti,t in enumerate(G['tiles']):
 tile=t['tile'];f=F[tile];b=B.get(tile);a=A.get(tile);lo,hi=t['boundsXZ'][1::2];cams=[q for q in Q if lo<=q['cameraLocalM'][2]<hi]
 if not b or not b['qualifiedBandCandidate']:continue
 bands=[(q['candidateStartVM'],q['candidateEndVM']) for q in a['bands']] if a else [(q['centerVM']-q['widthM']/2,q['centerVM']+q['widthM']/2) for q in b['bands']]
 th=f['orientationRadians'];rows0=[]
 for i,q in enumerate(cams):
  C=np.asarray(q['cameraLocalM']);z=C[2];x=float(np.interp(z,E[:,0],E[:,1]));zz=np.arange(max(lo,z-7),min(hi,z+7),step);xx=np.arange(x-4.8,x+4.8,step);X,Z=np.meshgrid(xx,zz);P=np.stack([X,gy(X,Z),Z],-1);d=P-C;dist=np.linalg.norm(d,axis=-1);ray=d@np.asarray(q['rotationCameraToWorld']);cen=np.interp(Z,E[:,0],E[:,1]);valid=(dist<10)&(dist>2.0)&(-d[...,1]/np.maximum(dist,1e-8)>.32)&(abs(X-cen)<3.5)
  lab=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));u,v=proj(ray,lab.shape[1],lab.shape[0]);L=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);im=cv2.imread(str(Path('native-route-train')/(q['id']+'.jpg')));u,v=proj(ray,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype('f4')/255;Y=rgb@np.array([.2126,.7152,.0722]);valid&=np.isin(L,[0,1])&(dyn==0)&(Y>.12)&(Y<.83);valid=cv2.erode(valid.astype('u1'),np.ones((5,5),'u1'))>0;U=np.cos(th)*X+np.sin(th)*Z;V=-np.sin(th)*X+np.cos(th)*Z
  for k,v in enumerate([U,V]):
   spec=next((q for q in f['axes'] if q['axis']==k),{})
   if spec.get('qualifiedWorldGrid'):valid&=abs((v/spec['pitchM']-spec['phase']+.5)%1-.5)*spec['pitchM']>.055
  dark=np.zeros(X.shape,bool);near=np.zeros(X.shape,bool)
  for l,h in bands:dark|=(V>l+.10)&(V<h-.10);near|=(abs(V-l)<.10)|(abs(V-h)<.10)
  valid&=~near;M0=valid&~dark;M1=valid&dark
  if min(M0.sum(),M1.sum())<1000:continue
  light=np.median(rgb[M0],axis=0);darkrgb=np.median(rgb[M1],axis=0);contrast=float((light-darkrgb).mean());# weak source class separation indicates geometry or lighting ambiguity
  if contrast<.025:continue
  rows0.append({'tile':tile,'cameraRole':'geometry-reserve' if i%3==1 else 'fit','lightPixels':int(M0.sum()),'darkPixels':int(M1.sum()),'medianLightSRGB':light.tolist(),'medianDarkSRGB':darkrgb.tolist(),'classRGBContrastMean':contrast})
 rows.extend(rows0);print(tile,len(rows0),sum(q['cameraRole']=='fit' for q in rows0),flush=True)
fit=[q for q in rows if q['cameraRole']=='fit'];assert fit;globalL=np.median([q['medianLightSRGB'] for q in fit],axis=0);globalD=np.median([q['medianDarkSRGB'] for q in fit],axis=0);tiles=[]
for t in G['tiles']:
 tile=t['tile'];a=[q for q in rows if q['tile']==tile and q['cameraRole']=='fit'];b=[q for q in rows if q['tile']==tile and q['cameraRole']=='geometry-reserve'];r={'tile':tile,'fitCameraCount':len(a),'geometryReserveCameraCount':len(b),'qualifiedLocalPalette':False}
 if len(a)>=2 and len(b)>=2:
  L=np.median([q['medianLightSRGB'] for q in a],axis=0);D=np.median([q['medianDarkSRGB'] for q in a],axis=0);R0=np.array([q['medianLightSRGB'] for q in b]);R1=np.array([q['medianDarkSRGB'] for q in b]);old=np.mean(abs(R0-globalL),axis=1)+np.mean(abs(R1-globalD),axis=1);new=np.mean(abs(R0-L),axis=1)+np.mean(abs(R1-D),axis=1);qual=bool((new<old).sum()>=max(2,int(np.ceil(.67*len(b)))) and new.mean()<old.mean()*.80);r.update({'fitMedianLightSRGB':L.tolist(),'fitMedianDarkSRGB':D.tolist(),'globalPriorReserveMAE':float(old.mean()/2),'localReserveMAE':float(new.mean()/2),'reserveWins':int((new<old).sum()),'relativeReductionPct':float(100*(1-new.mean()/max(old.mean(),1e-8))),'qualifiedLocalPalette':qual})
 tiles.append(r)
rep={'sourceCamerasWithDistinctGroundClasses':len(rows),'fitSourceCameras':len(fit),'globalFitMedianLightSRGB':globalL.tolist(),'globalFitMedianDarkSRGB':globalD.tolist(),'qualifiedLocalPalettes':sum(q['qualifiedLocalPalette'] for q in tiles),'tiles':tiles,'limits':'Source dusk radiance under actual distributed light and exposure, not diffuse material albedo. Independent camera source palette consistency only. Do not directly convert to emission or select without physical illumination calibration.'};(o/'dusk-palette-1435-public.json').write_text(json.dumps(rep,indent=2));(o/'per-camera-dusk-1435-private.json').write_text(json.dumps(rows,indent=2));print(rep,flush=True)
im=Image.new('RGB',(950,70+len(tiles)*37),'#222');dr=ImageDraw.Draw(im);dr.text((15,10),'Measured dusk source stone light/dark radiance by tile | not an actual render',fill='white')
for i,q in enumerate(tiles):
 y=40+i*37;dr.text((10,y+5),q['tile']+' '+str(q['fitCameraCount'])+'/'+str(q['geometryReserveCameraCount']),fill='white')
 if 'fitMedianLightSRGB' not in q:continue
 for j,k in enumerate(['fitMedianLightSRGB','fitMedianDarkSRGB']):
  r=tuple(np.uint8(np.clip(q[k],0,1)*255));dr.rectangle((180+200*j,y,360+200*j,y+27),fill=r)
 dr.text((600,y+5),('qualified ' if q['qualifiedLocalPalette'] else 'unqualified ')+f"{q['relativeReductionPct']:.1f}%",fill='#78dca4' if q['qualifiedLocalPalette'] else '#ddd')
im.save(o/'dusk-palette-1435-private.jpg',quality=94)
