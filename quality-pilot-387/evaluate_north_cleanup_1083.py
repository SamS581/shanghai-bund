"""Actual independent source-camera compare base / disabled projector /
fixed gated facades / physical facade alternative. Source conservative sky,
building, static and fixed visibly corrupted base region tracked separately.
Memorial ROI frozen to independent reserve edge annotation, not fitted colors."""
import json,numpy as np,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import minimum_filter
p=Path(__file__).resolve().parent;s=p/'north-context-1016';d=p/'north-arch-1058-actual';variants=sys.argv[1:] or ['noproj','cleanface','physicalface'];V=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='holdout'];P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
# Candidate-independent rectangles around the conspicuous lamp artifact in
# the old actual frames (not exact annotated physical object locations).
ghost={'holdout--160':[520,383,615,499],'holdout--83':[410,395,540,495]}
memorial={'holdout--160':[158,226,222,445],'holdout--83':[155,241,220,437],'holdout-121':[124,303,162,422]}
keys=[q for q in V if all((d/(q['name']+'-'+v+'-oidn.png')).exists() for v in variants)];assert keys,'No complete comparison';rows=[];out=Image.new('RGB',(450*(len(variants)+2),350*len(keys)),'#222');dr=ImageDraw.Draw(out)
for i,q in enumerate(keys):
 k=q['name'];ims=[Image.open(s/(k+'-private.png')).convert('RGB')]+[Image.open(d/(k+'-'+v+'-oidn.png')).convert('RGB') for v in ['base']+variants];W,H=ims[1].size;ref=np.asarray(ims[0].resize((W,H),Image.Resampling.LANCZOS),dtype='f4')/255.;yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/q['F'],(yy+.5-H/2)/q['F'],np.ones_like(xx)],-1)@np.asarray(q['R']);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);cam=min(P,key=lambda a:np.linalg.norm(np.array(a['cameraLocalM'])-q['C']));assert np.linalg.norm(np.array(cam['cameraLocalM'])-q['C'])<.1;rays=rays@np.asarray(cam['rotationCameraToWorld']);u=np.mod(np.arctan2(rays[...,0],-rays[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(rays[...,1],-1,1))/np.pi;L=np.asarray(Image.open(Path('capture/holdout')/(cam['id']+'-labels.png')));lh,lw=L.shape;L0=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];sky=minimum_filter((L0==10).astype('u1'),size=5)>0;building=minimum_filter((L0==2).astype('u1'),size=3)>0
 masks={'fixedSky':sky,'fixedBuilding':building,'fixedSkyBuilding':sky|building,'whole':np.ones((H,W),bool)}
 if k in ghost:
  x0,y0,x1,y1=ghost[k];masks['priorVisibleArtifactRect']=(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
 if k in memorial:
  x0,y0,x1,y1=memorial[k];masks['fixedMemorialRect']=(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
 row={'case':k,'metrics':{}}
 for j,(name,im) in enumerate(zip(['actual photo','base']+variants,ims)):
  if j:
   a=np.asarray(im,dtype='f4')/255.;e=np.abs(a-ref).mean(-1);row['metrics'][name]={m:{'pixels':int(mask.sum()),'mae':float(e[mask].mean()) if mask.any() else None} for m,mask in masks.items()}
  im=im.resize((450,320),Image.Resampling.LANCZOS);out.paste(im,(450*j,350*i));dr.text((450*j+4,350*i+322),k+' | '+name,font=font,fill='white')
 rows.append(row)
slug='-'.join(variants);out.save(d/(slug+'-1083-proof-private.jpg'),quality=94);report={'variants':variants,'rows':rows,'limits':'Independent actual native-camera images. Sky/building are fixed semantic source regions; artifact rectangle predeclared from BASE visual failure, descriptive only; memorial rectangle predeclared from held-out edge check. No selective best-view claim.'};(d/(slug+'-1083-public.json')).write_text(json.dumps(report,indent=2));print(report)
