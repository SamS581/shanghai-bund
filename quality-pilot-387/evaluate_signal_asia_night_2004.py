"""Actual corrected eye-height source16 comparison with the same predefined
warm masonry mask in every view. Source training image is a separate 2019
photograph; source16 is a nearby 2025 view, geometry alignment approximate."""
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'night-reference-west-eye-pose-private.json'));f,k=D['parameters'][3:];s=np.asarray(Image.open(R/'northern-night-expanded-originals-private/night-original-16.jpg').convert('RGB').resize((756,567)))/255
X,Y=np.meshgrid(np.arange(756),np.arange(567));qd=np.stack([((X+.5)/.75-504)/f,((Y+.5)/.75-378)/f],-1);q=qd.copy()
for _ in range(20):q=qd/(1+k*np.sum(q*q,axis=-1,keepdims=True))
ix=(q[...,0]*f+504)*.75-.5;iy=(q[...,1]*f+378)*.75-.5
d=json.load(open(R/'night-reference-west-visible-actors-private.json'));mask=np.zeros((567,756),bool)
for r in d['records']:
 if r['object']!='1651 Asia and Club licensed reference geometry':continue
 x,y=r['x'],r['y'];a=int(x*.75);b=int(y*.75)
 if 0<=x<320 and 278<=y<360 and r['normal'][0]>.75 and abs(r['normal'][2])<.25:
  mask[max(0,b-1):b+2,max(0,a-1):a+2]=True
roi=mask&(s.mean(2)>.36)&(s[:,:,0]-s[:,:,2]>.14);mask&=(Y>.75*278)&(Y<.75*360);Ycoef=np.array([.2126,.7152,.0722]);result={}
tags=['prior-eye','asia-source-eye','asia-registered-eye'];ims=[('Source16 real view',s)]
for tag in tags:
 p=R/f'night-reference-16-{tag}-actual-private.png'
 if not p.exists():continue
 a=np.asarray(Image.open(p).convert('RGB'))/255;a=np.stack([map_coordinates(a[:,:,c],[iy,ix],order=1,mode='constant',cval=0)for c in range(3)],-1);result[tag]={'warmSourceRegionMAE':float(np.abs(a-s)[roi].mean()),'warmSourceMedianLuma':float(np.median((s@Ycoef)[roi])),'renderMedianLuma':float(np.median((a@Ycoef)[roi])),'wideSourceMaskMAE':float(np.abs(a-s)[mask].mean()),'maskPixels':int(roi.sum())};ims.append((tag,a))
sheet=Image.new('RGB',(756*len(ims),595),'#222');draw=ImageDraw.Draw(sheet)
for i,(label,a) in enumerate(ims):sheet.paste(Image.fromarray(np.uint8(np.clip(a*255,0,255))),(756*i,25));draw.text((756*i+8,5),label,fill='white')
sheet.save(R/'CP1136-asia-night-eye-comparison-private.jpg',quality=93);(R/'CP1136-asia-night-eye-metrics-private.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
