"""Actual physical sky/river color and image texture comparison against fixed
source camera masks. Water ROI is marked only on independent source photographs,
and source sky labels determine fixed sky-only evaluation."""
import json,zipfile,io,numpy as np,sys
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-next-reserve-cameras-private.json'))};Q=json.load(open(R/'original-corridor-next-water-reserve-rois-private.json'))
mode=sys.argv[1] if len(sys.argv)>1 else 'sky-water';assert mode in ('sky','sky-water','sky-water-v2');rows=[int(x)for x in sys.argv[2:]] or [45,53]
out=[];sheet=Image.new('RGB',(1350,250*len(rows)),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate(rows):
 q=P[i];c=C[i];assert q['role']=='holdout';W,H=c['resolution'];x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);l=np.stack([(x-c['principal'][0])/c['focalPx'],(y-c['principal'][1])/c['focalPx'],np.ones_like(x)],-1)@np.asarray(c['cameraFrame']);l/=np.linalg.norm(l,axis=-1,keepdims=True)
 rays=l@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-rays[...,0],rays[...,2]);e=np.arcsin(np.clip(rays[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{q['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-e/np.pi)*h,0,h-1).astype(int),np.minimum(((theta/(2*np.pi)+.5)%1)*w,w-1).astype(int)]
 sky=binary_erosion(label==10,iterations=7)&(y<100)
 m=Image.new('L',(W,H));d=ImageDraw.Draw(m);poly=Q[str(i)]
 if i==53:
  d.polygon([tuple(t)for t in poly[:5]],fill=255);d.polygon([tuple(t)for t in poly[5:]],fill=255)
 else:d.polygon([tuple(t)for t in poly],fill=255)
 water=binary_erosion(np.asarray(m)>0,iterations=4)
 src=np.asarray(Image.open(R/f'original-corridor-{i}-holdout-source-private.jpg').convert('RGB'),float)/255
 a=np.asarray(Image.open(R/f'original-corridor-next-cleanup-{i}-actual-private.png').convert('RGB'),float)/255;b=np.asarray(Image.open(R/f'original-corridor-next-{mode}-{i}-actual-private.png').convert('RGB'),float)/255
 rec=dict(row=i)
 for k,t in [('sky',sky),('water',water),('full',np.ones_like(sky))]:
  p=float(np.mean(abs(a[t]-src[t])));r=float(np.mean(abs(b[t]-src[t])));rec[k]=dict(pixels=int(t.sum()),priorError=p,afterError=r,reduction=1-r/p)
  if k=='water':
   hp=lambda v:float((v.mean(-1)-gaussian_filter(v.mean(-1),2.5))[t].std())
   rec[k].update(referenceHighpassStd=hp(src),priorHighpassStd=hp(a),afterHighpassStd=hp(b))
 print(rec,flush=True);out.append(rec)
 for k,(lab,img) in enumerate([('source / independent reserve',src),('prior physical scene',a),(mode+' physical candidate',b)]):
  sheet.paste(Image.fromarray(np.uint8(np.clip(img*255,0,255))).resize((450,225)),(k*450,j*250+20));draw.text((k*450+5,j*250+3),f'{i} {lab}',fill='white')
sheet.save(R/f'original-corridor-next-{mode}-comparison-private.jpg',quality=94)
(R/f'original-corridor-next-{mode}-metrics-private.json').write_text(json.dumps(out,indent=2))
