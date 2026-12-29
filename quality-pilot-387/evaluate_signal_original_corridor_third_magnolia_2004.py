"""Compare existing Magnolia face texture and candidate at two wholly
withheld pano cameras, with fixed projected face masks intersected with
source static building labels. Existing mapped geometry is unchanged."""
import numpy as np,json,zipfile,io,sys
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-third-magnolia-existing-faces-private.json'));C={q['row']:q for q in json.load(open(R/'original-corridor-third-reserve-cameras-private.json'))};Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];mode=sys.argv[1] if len(sys.argv)>1 else 'magnolia';assert mode in ('magnolia','north-quality');out=[];sheet=Image.new('RGB',(1350,650),'#222');dr=ImageDraw.Draw(sheet)
for j,i in enumerate([61,72]):
 q=C[i];p=P[i];assert q['part']=='holdout' and p['role']=='holdout';W,H=q['resolution'];mask=Image.new('L',(W,H));d=ImageDraw.Draw(mask)
 for fi in (10,11):
  xyz=np.array(D[fi]['vertices'])[:,[0,2,1]]*[1,1,-1];v=(xyz-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;u=np.asarray(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None];d.polygon([tuple(x)for x in u],fill=255)
 arr=np.asarray(mask)>0;X,Y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);l=np.stack([(X-q['principal'][0])/q['focalPx'],(Y-q['principal'][1])/q['focalPx'],np.ones_like(X)],-1)@np.asarray(q['cameraFrame']);l/=np.linalg.norm(l,axis=-1,keepdims=True);r=l@np.asarray(p['rotationCameraToWorld']);theta=np.arctan2(-r[...,0],r[...,2]);e=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-e/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)];m=arr&(label==2)
 src=np.asarray(Image.open(R/f'original-corridor-{i}-holdout-source-private.jpg').convert('RGB'),float)/255;a=np.asarray(Image.open(R/f'original-corridor-third-sky-water-v2-{i}-actual-private.png').convert('RGB'),float)/255;b=np.asarray(Image.open(R/f'original-corridor-third-{mode}-{i}-actual-private.png').convert('RGB'),float)/255
 p0=float(np.mean(abs(a[m]-src[m])));p1=float(np.mean(abs(b[m]-src[m])));out.append(dict(row=i,physicalFacePixels=int(arr.sum()),fixedSourceBuildingPixels=int(m.sum()),priorError=p0,newError=p1,reduction=1-p1/p0))
 y,x=np.nonzero(arr);rect=(max(0,x.min()-20),max(0,y.min()-12),min(W,x.max()+20),min(H,y.max()+12))
 for k,(name,img)in enumerate([('Whole-photo source',src),('Prior mapped facade',a),('Candidate mapped facade',b)]):
  c=Image.fromarray(np.uint8(img*255)).crop(rect);c.thumbnail((400,280));scale=min(400/c.width,280/c.height);c=c.resize((int(c.width*scale),int(c.height*scale)));sheet.paste(c,(k*450,j*325+25));dr.text((k*450+6,j*325+5),f'{i} {name}',fill='white')
sheet.save(R/'original-corridor-third-magnolia-actual-comparison-private.jpg',quality=94);(R/'original-corridor-third-magnolia-actual-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
