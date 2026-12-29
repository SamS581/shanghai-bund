"""Actual same-camera independent west-facing physical scene comparison.
Fixed source semantic masks computed from withheld panoramas, not optimized
used for model fitting. Exclude source people and vehicles from static scores."""
import json,zipfile,io,numpy as np,sys,os
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-third-west-reserve-reference-cameras-private.json'))}
mode=sys.argv[1] if len(sys.argv)>1 else 'combined';assert mode in ('canopy','landward','combined','hull','textured','kiosk','visitors','asset','hybrid','denseproxy','hybrid-facade','hybrid-dense','hybrid-shrubs','hybrid-mapped','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined')
prior={'hull':'combined','textured':'hull','kiosk':'textured','visitors':'kiosk','asset':'visitors','hybrid':'denseproxy','denseproxy':'asset','hybrid-facade':'hybrid','hybrid-dense':'hybrid','hybrid-shrubs':'hybrid','hybrid-mapped':'hybrid','hybrid-seating':'hybrid-shrubs','hybrid-street':'hybrid-seating','hybrid-seat-toned':'hybrid-seating','hybrid-street-atlas':'hybrid-seating','hybrid-traffic':'hybrid-street-combined','hybrid-street-combined':'hybrid-seating'}.get(mode,'prior')
prior=os.environ.get('BUND_PRIOR',prior)
suffix='no-crowd-actual' if os.environ.get('BUND_CROWD','1')=='0' else 'actual'
rows=[int(x) for x in sys.argv[2:]] or [61,72,79];sheet=Image.new('RGB',(1350,250*len(rows)),'#222');draw=ImageDraw.Draw(sheet);out=[]
for j,i in enumerate(rows):
 q=P[i];c=C[i];assert q['role']=='holdout' and c['part']=='holdout';W,H=c['resolution'];x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);l=np.stack([(x-c['principal'][0])/c['focalPx'],(y-c['principal'][1])/c['focalPx'],np.ones_like(x)],-1)@np.asarray(c['cameraFrame']);l/=np.linalg.norm(l,axis=-1,keepdims=True)
 rays=l@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-rays[...,0],rays[...,2]);e=np.arcsin(np.clip(rays[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{q['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-e/np.pi)*h,0,h-1).astype(int),np.minimum(((theta/(2*np.pi)+.5)%1)*w,w-1).astype(int)]
 src=np.asarray(Image.open(R/f'original-corridor-third-west-{i}-holdout-source-private.jpg').convert('RGB'),float)/255
 a=np.asarray(Image.open(R/f'original-corridor-third-west-{prior}-{i}-{suffix}-private.png').convert('RGB'),float)/255;b=np.asarray(Image.open(R/f'original-corridor-third-west-{mode}-{i}-{suffix}-private.png').convert('RGB'),float)/255
 masks={'fullFrame':np.ones_like(label,bool),'static':np.isin(label,range(11)),'building':np.isin(label,(2,3)),'vegetation':label==8,'lowerGround':np.isin(label,(0,1))&(y>H*.52)}
 roiPath=R/'original-corridor-third-west-shrub-seat-reserve-rois-private.json'
 if roiPath.exists():
  marked=json.load(open(roiPath))
  if str(i) in marked:
   rr=Image.new('L',(W,H));ImageDraw.Draw(rr).polygon([tuple(p)for p in marked[str(i)]],fill=255);roi=np.asarray(rr)>0
   masks['fixedLowShrub']=roi&(label==8);masks['fixedLowSeat']=roi&np.isin(label,(3,4));masks['fixedLowAllStatic']=roi&np.isin(label,range(11))

 streetPath=R/'original-corridor-third-west-street-reserve-rois-private.json'
 if streetPath.exists():
  st=json.load(open(streetPath))
  if str(i) in st:
   rr=Image.new('L',(W,H));ImageDraw.Draw(rr).polygon([tuple(p)for p in st[str(i)]],fill=255);roi=np.asarray(rr)>0
   masks['fixedStreetRoad']=roi&np.isin(label,(0,1));masks['fixedStreetAllStatic']=roi&np.isin(label,range(11))
 rec=dict(row=i)
 for k,m in masks.items():
  if m.sum()<100:continue
  p=float(np.mean(abs(a[m]-src[m])));r=float(np.mean(abs(b[m]-src[m])));rec[k]=dict(pixels=int(m.sum()),priorError=p,afterError=r,reduction=1-r/p)
 print(rec,flush=True);out.append(rec)
 for k,(lab,img) in enumerate([('source / independent reserve',src),(prior+' physical scene',a),(mode+' physical candidate',b)]):
  sheet.paste(Image.fromarray(np.uint8(np.clip(img*255,0,255))).resize((450,225)),(k*450,j*250+20));draw.text((k*450+5,j*250+3),f'{i} {lab}',fill='white')
sheet.save(R/f'original-corridor-third-west-{mode}-comparison-private.jpg',quality=94)
(R/f'original-corridor-third-west-{mode}-metrics-private.json').write_text(json.dumps(out,indent=2))
