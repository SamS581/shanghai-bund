"""Actual same-camera raw source comparison for new contiguous fourth deck.
Whole-photo reserves not used for source geometry or texture fitting.
Fixed semantic masks; report physical navigation separately."""
import numpy as np,json,zipfile,io,sys,os
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];region=sys.argv[1];assert region in ('fifth','sixth');C={q['row']:q for q in json.load(open(R/f'original-corridor-{region}-reserve-cameras-private.json'))};native=os.environ.get('BUND_NATIVE')=='1';prior=os.environ.get('BUND_PRIOR','baseline');assert prior in ('baseline','full');suffix='native-actual' if native else 'actual';sourceSuffix='native-holdout-source-private.jpg' if native else 'holdout-source-private.jpg';rows=[int(x)for x in sys.argv[2:]] or list(C)[:2];out=[];sheet=Image.new('RGB',(1350,250*len(rows)),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate(rows):
 q=C[i];p=P[i];assert q['part']=='holdout' and p['role']=='holdout';W,H=q['resolution'];x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);l=np.stack([(x-q['principal'][0])/q['focalPx'],(y-q['principal'][1])/q['focalPx'],np.ones_like(x)],-1)@np.array(q['cameraFrame']);l/=np.linalg.norm(l,axis=-1,keepdims=True);r=l@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-r[...,0],r[...,2]);e=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-e/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 ims=[Image.open(R/f'original-corridor-{i}-{sourceSuffix}').convert('RGB'),Image.open(R/f'original-corridor-{region}-dusk-{prior}-{i}-{suffix}-private.png').convert('RGB'),Image.open(R/f'original-corridor-{region}-dusk-full-{i}-{suffix}-private.png').convert('RGB')];c,a,b=[np.asarray(z,float)/255 for z in ims];rec=dict(row=i)
 for k,m in [('fixedGround',np.isin(label,(0,1))&(y>H*.46)),('fixedRailPier',np.isin(label,(3,4,5))&(y>H*.24)),('allStatic',np.isin(label,range(11)))]:
  if m.sum()<100:continue
  p0=float(abs(a[m]-c[m]).mean());p1=float(abs(b[m]-c[m]).mean());rec[k]=dict(pixels=int(m.sum()),priorError=p0,newError=p1,reduction=1-p1/p0)
 out.append(rec)
 for k,(im,lab) in enumerate(zip(ims,['Independent source','Prior regional physical raw','Full physical corridor raw'])):sheet.paste(im.resize((450,225)),(k*450,j*250+22));draw.text((k*450+5,j*250+4),f'{i} {lab}',fill='white')
sheet.save(R/f'original-corridor-{region}-{suffix}-{prior}-comparison-private.jpg',quality=94);(R/f'original-corridor-{region}-{suffix}-{prior}-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
