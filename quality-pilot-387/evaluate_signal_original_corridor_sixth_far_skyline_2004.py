"""Fixed-mask actual raw same-camera scenic skyline/sky evaluation against
whole reserves. No reserve color included in fitted source material."""
import json,numpy as np,zipfile,io,sys
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-east-holdout-cameras-private.json'))};D=json.load(open(R/'original-corridor-sixth-far-skyline-prep-private.json'));V=np.array(D['vertices']);Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rows=[int(x)for x in sys.argv[1:]] or [158,164];out=[];sheet=Image.new('RGB',(1350,250*len(rows)),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate(rows):
 q=C[i];p=P[i];assert q['part']==p['role']=='holdout';M=np.array(q['cameraFrame']);O=B@np.array(q['cameraLocalM']);v=(V-O)@B@M.T;px=np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2:];lo=px.min(0);hi=px.max(0);W,H=q['resolution'];x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5)
 l=np.stack([(x-q['principal'][0])/q['focalPx'],(y-q['principal'][1])/q['focalPx'],np.ones_like(x)],-1)@M;l/=np.linalg.norm(l,axis=-1,keepdims=True);r=l@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)];region=(x>=lo[0])&(x<=hi[0])&(y>lo[1])&(y<hi[1])
 ims=[Image.open(R/f'original-corridor-sixth-east-{i}-holdout-source-private.jpg').convert('RGB'),Image.open(R/f'original-corridor-sixth-east-dusk-holdout-{i}-reflection-native-actual-private.png').convert('RGB'),Image.open(R/f'original-corridor-sixth-east-dusk-holdout-{i}-far-skyline-reflection-native-actual-private.png').convert('RGB')];assert all(im.size==(900,450)for im in ims);c,a,b=[np.asarray(z,float)/255 for z in ims];rec={'row':i}
 for key,m in [('fixedFarBuilding',region&(label==2)),('fixedFarArea',region&(y<205)&np.isin(label,(2,6,8,10))),('fixedSky',binary_erosion(label==10,iterations=5)&(y<185)),('wholeStatic',np.isin(label,range(11)))]:
  if m.sum()<100:continue
  e0=float(np.mean(abs(a[m]-c[m])));e1=float(np.mean(abs(b[m]-c[m])));rec[key]=dict(pixels=int(m.sum()),priorError=e0,newError=e1,reduction=1-e1/e0)
 out.append(rec)
 for k,(im,label)in enumerate(zip(ims,['Independent source','Prior source-reflection scene','Far skyline + source sky raw'])):sheet.paste(im.resize((450,225)),(k*450,j*250+22));draw.text((k*450+5,j*250+4),f'{i} {label}',fill='white')
sheet.save(R/'original-corridor-sixth-east-far-skyline-actual-comparison-private.jpg',quality=94);(R/'original-corridor-sixth-east-far-skyline-actual-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
