"""Fixed source vegetation region on wholly withheld north-facing photos.
Comparisons isolate added source-constrained future canopy proxies. Raw
actual render only; synthetic visitors remain identical in prior/candidate."""
import json,zipfile,io,numpy as np,sys
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-third-reserve-cameras-private.json'))}
mode=sys.argv[1] if len(sys.argv)>1 else 'vendor-future';assert mode in ('vendor-future','vendor-future-hull','vendor-north-faces');base='vendor' if mode=='vendor-future' else 'vendor-future';stem='original-corridor-future-canopy' if mode=='vendor-future' else ('original-corridor-future-canopy-hull-actual' if mode=='vendor-future-hull' else 'original-corridor-north-mapped-faces-actual');out=[];sheet=Image.new('RGB',(1350,250),'#222');draw=ImageDraw.Draw(sheet)
for i in [72]:
 q=C[i];p=P[i];assert q['part']=='holdout' and p['role']=='holdout';W,H=q['resolution'];x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);l=np.stack([(x-q['principal'][0])/q['focalPx'],(y-q['principal'][1])/q['focalPx'],np.ones_like(x)],-1)@np.array(q['cameraFrame']);l/=np.linalg.norm(l,axis=-1,keepdims=True);r=l@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-r[...,0],r[...,2]);e=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-e/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 # Source vegetation crown band, bounds fixed before candidate render.
 roi=(x<310)&(y>90)&(y<188);source=Image.open(R/f'original-corridor-{i}-holdout-source-private.jpg').convert('RGB');prior=Image.open(R/f'original-corridor-third-{base}-{i}-actual-private.png').convert('RGB');after=Image.open(R/f'original-corridor-third-{mode}-{i}-actual-private.png').convert('RGB');a=np.array(prior,float)/255;b=np.array(after,float)/255;c=np.array(source,float)/255
 rec=dict(row=i)
 for k,m in [('fixedFutureCrown',roi&(label==8)),('fixedCrownBandStatic',roi&np.isin(label,range(11))),('fixedNorthBuildings',np.isin(label,(2,3))&(y<H*.46)),('allStatic',np.isin(label,range(11)))]:
  if m.sum()<100:continue
  q0=float(abs(a[m]-c[m]).mean());q1=float(abs(b[m]-c[m]).mean());rec[k]=dict(pixels=int(m.sum()),priorError=q0,afterError=q1,reduction=1-q1/q0)
 out.append(rec)
 for j,(im,lab) in enumerate([(source,'Independent whole-photo source'),(prior,'Prior regional integrated render'),(after,'Candidate future canopy context')]):sheet.paste(im.resize((450,225)),(j*450,22));draw.text((j*450+5,4),lab,fill='white')
sheet.save(R/f'{stem}-comparison-private.jpg',quality=94);(R/f'{stem}-metrics-private.json' if mode!='vendor-future' else R/f'{stem}-actual-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
