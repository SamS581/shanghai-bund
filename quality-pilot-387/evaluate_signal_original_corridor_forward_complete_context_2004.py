"""Fixed semantic regions and matched actual camera images. No fitting on
whole-photo holdouts. Report vegetation, sky, building and static upper ROI."""
import json,zipfile,io,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-holdout-cameras-private.json'))};out=[];rows=[151,164]
sheet=Image.new('RGB',(1760,600),'#222');draw=ImageDraw.Draw(sheet)
for j,row in enumerate(rows):
 q=C[row];p=P[row];assert q['part']==p['role']=='holdout';M=np.asarray(q['cameraFrame']);W,H=880,560;gx,gy=np.meshgrid((np.arange(W,dtype=np.float32)+.5)*1100/W,(np.arange(H,dtype=np.float32)+.5)*700/H);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 roi=(gx<610)&(gy<440);groups={'sky':(label==10)&roi,'vegetation':(label==8)&roi,'building':(label==2)&roi,'upperStatic':np.isin(label,[2,6,8,10])&roi,'lowerGround':np.isin(label,[0,1])&(gy>365)}
 src=Image.open(R/f'original-corridor-sixth-forward-{row}-holdout-source-private.jpg').convert('RGB').resize((W,H),Image.Resampling.LANCZOS)
 ims=[src]+[Image.open(R/f'original-corridor-sixth-forward-{row}-{v}-actual-private.png').convert('RGB')for v in ['prior','complete','context']]
 a=np.array(src,np.float32)/255;errs=[np.mean(abs(a-np.array(im,np.float32)/255),axis=-1)for im in ims[1:]]
 m=dict(row=row)
 for name,region in groups.items():
  values=[float(e[region].mean()) for e in errs];m[name]=dict(pixels=int(region.sum()),priorMAE=values[0],completeMAE=values[1],contextMAE=values[2],completeReductionPct=(values[0]-values[1])/values[0]*100,contextReductionPct=(values[0]-values[2])/values[0]*100)
 out.append(m)
 for k,(n,im) in enumerate(zip(['withheld source','prior actual','complete/canopy actual','endpoint context actual'],ims)):
  xx=k*440;yy=j*300;draw.text((xx+5,yy+5),f'{row} {n}',fill='white');sheet.paste(im.resize((440,280)),(xx,yy+20))
 print(m,flush=True)
sheet.save(R/'original-corridor-sixth-forward-complete-context-ab-comparison-private.jpg',quality=92);(R/'original-corridor-sixth-forward-complete-context-ab-metrics-private.json').write_text(json.dumps(out,indent=2))
