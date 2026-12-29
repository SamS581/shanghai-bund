"""Compare actual independent sky frames on masks defined solely from withheld labels.
Sky interiors are eroded to avoid uncertain object boundaries; building and water
regions are diagnostic and water changes may reflect time-dependent motion.
"""
import json,zipfile,io,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.ndimage import binary_erosion
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-middle-pudong-holdout-cameras-private.json'))};out=[];rows=[72,85,95]
sheet=Image.new('RGB',(1650,1110),'#222');draw=ImageDraw.Draw(sheet)
for j,row in enumerate(rows):
 q=C[row];p=P[row];assert q['part']==p['role']=='holdout';M=np.asarray(q['cameraFrame']);W,H=880,560;gx,gy=np.meshgrid((np.arange(W,dtype=np.float32)+.5)*1100/W,(np.arange(H,dtype=np.float32)+.5)*700/H);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 src=Image.open(R/f'original-corridor-middle-pudong-{row}-holdout-source-private.jpg').convert('RGB').resize((W,H),Image.Resampling.LANCZOS);prior=Image.open(R/f'original-corridor-middle-pudong-{row}-prior-actual-private.png').convert('RGB');new=Image.open(R/f'original-corridor-middle-pudong-{row}-analytic-sky-actual-private.png').convert('RGB');a,b,c=[np.array(im,np.float32)/255 for im in [src,prior,new]];err0=np.mean(abs(a-b),axis=-1);err1=np.mean(abs(a-c),axis=-1)
 m=dict(row=row)
 for name,region in [('interiorSky',binary_erosion(label==10,iterations=4)&(gy<405)),('allBuilding',((label==2)|(label==6))&(gy<405)),('wholeFrame',np.ones((H,W),bool))]:
  v0=float(err0[region].mean());v1=float(err1[region].mean());m[name]=dict(pixels=int(region.sum()),priorMAE=v0,newMAE=v1,reductionPct=(v0-v1)/v0*100)
 out.append(m)
 for k,(n,im) in enumerate(zip(['withheld source','prior physical actual','analytic sky actual'],[src,prior,new])):
  xx=k*550;yy=j*370;draw.text((xx+5,yy+5),f'{row} {n}',fill='white');sheet.paste(im.resize((550,350)),(xx,yy+20))
 print(m,flush=True)
sheet.save(R/'original-corridor-middle-analytic-sky-ab-comparison-private.jpg',quality=92);(R/'original-corridor-middle-analytic-sky-ab-metrics-private.json').write_text(json.dumps(out,indent=2))
