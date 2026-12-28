"""Exact reserved source cropped render comparisons for atlas feature warp
and shallow physical relief. Fixed source-only static and central masks.
Source photo geometry still approximate; preserve any stronger prior."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');out={}
for i in (52,53):
 m=json.loads((R/f'asia-club-wall0-reserve{i}-tone-crop-private.json').read_text());a=np.asarray(Image.open(R/f'asia-club-wall0-reserve{i}-tone-render-private.png').convert('RGB'),np.float32)/255;src=np.asarray(Image.open(R/f'asia-club-wall0-reserve{i}-private.jpg').convert('RGB').resize(tuple(m['full'])).crop(tuple(m['crop'])).resize((a.shape[1],a.shape[0])),np.float32)/255;h,w=a.shape[:2];y,x=np.indices((h,w));r,g,b=src.transpose(2,0,1);l=src@np.array([.2126,.7152,.0722]);mask=(y<h*.48)&(x>w*.025)&(x<w*.975)&(l>.04)&(~((g>r*.88)&(g>b*1.13)&(l<.48)))&(~((l>.82)&(b>.72)));central=mask&(x>w*.32)&(x<w*.73)&(y>h*.12)&(y<h*.45)
 def high(z):
  p=z@np.array([.2126,.7152,.0722]);return p-cv2.GaussianBlur(p,(0,0),1.4)
 rec={}
 for v in ('tone','relief','compact','physical'):
  f=R/f'asia-club-wall0-reserve{i}-{v}-render-private.png'
  if not f.exists():continue
  z=np.asarray(Image.open(f).convert('RGB'),np.float32)/255;assert z.shape==a.shape
  rec[v]={'staticPixels':int(mask.sum()),'centralPixels':int(central.sum()),'staticRGBError':float(np.mean(np.abs(z[mask]-src[mask]))),'centralRGBError':float(np.mean(np.abs(z[central]-src[central]))),'centralHighpassError':float(np.mean(np.abs(high(z)[central]-high(src)[central])))}
 out[str(i)]=rec
(R/'asia-club-wall0-relief-reserve-public.json').write_text(json.dumps({'limits':'Two exactly calibrated whole reserved source photos; actual renderer static/central upper source mask. No training source in observation; actual photo geometry and lighting differ.','views':out},indent=2));print(json.dumps(out,indent=2))
