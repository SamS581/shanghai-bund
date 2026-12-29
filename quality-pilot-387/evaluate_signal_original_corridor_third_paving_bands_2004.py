"""Evaluate the sharpening on two wholly withheld source photographs.
Only source semantic pavement in foreground fixed mask; geometry unchanged."""
import numpy as np,json,zipfile,io,sys
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.load(open(R/'original-corridor-third-reserve-cameras-private.json'))};Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];mode=sys.argv[1] if len(sys.argv)>1 else 'paving';assert mode in ('paving','north-quality');out=[];sheet=Image.new('RGB',(1350,500),'#222');d=ImageDraw.Draw(sheet)
for j,i in enumerate([61,72]):
 q=C[i];p=P[i];assert q['part']=='holdout' and p['role']=='holdout';W,H=q['resolution'];X,Y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);l=np.stack([(X-q['principal'][0])/q['focalPx'],(Y-q['principal'][1])/q['focalPx'],np.ones_like(X)],-1)@np.asarray(q['cameraFrame']);l/=np.linalg.norm(l,axis=-1,keepdims=True);r=l@np.asarray(p['rotationCameraToWorld']);theta=np.arctan2(-r[...,0],r[...,2]);e=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-e/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)];m=np.isin(label,(0,1))&(Y>.58*H)
 src=np.asarray(Image.open(R/f'original-corridor-{i}-holdout-source-private.jpg').convert('RGB'),float)/255;a=np.asarray(Image.open(R/f'original-corridor-third-sky-water-v2-{i}-actual-private.png').convert('RGB'),float)/255;b=np.asarray(Image.open(R/f'original-corridor-third-{mode}-{i}-actual-private.png').convert('RGB'),float)/255
 p0=float(np.mean(abs(a[m]-src[m])));p1=float(np.mean(abs(b[m]-src[m])));out.append(dict(row=i,sourceStaticPavementPixels=int(m.sum()),priorError=p0,newError=p1,reduction=1-p1/p0))
 for k,(name,img)in enumerate([('Wholly withheld source',src),('Prior source material',a),('Fitted physical band color',b)]):
  im=Image.fromarray(np.uint8(img*255)).crop((0,int(.50*H),W,H));sheet.paste(im.resize((450,225)),(k*450,j*250+22));d.text((k*450+5,j*250+4),str(i)+' '+name,fill='white')
sheet.save(R/'original-corridor-third-paving-bands-actual-comparison-private.jpg',quality=94);(R/'original-corridor-third-paving-bands-actual-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
