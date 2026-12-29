"""Whole-photo withheld raw sky-only comparison with same calibrated cameras.
Source segmentation fixes the region independent of candidate rendering.
"""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-first-pudong-holdout-cameras-private.json'))};out=[];sheet=Image.new('RGB',(1536,676),'#222');draw=ImageDraw.Draw(sheet)
for i,row in enumerate((15,27)):
 q=C[row];p=P[row];assert q['part']==p['role']=='holdout';M=np.asarray(q['cameraFrame']);W,H=880,560;gx,gy=np.meshgrid((np.arange(W,dtype=np.float32)+.5)*1100/W,(np.arange(H,dtype=np.float32)+.5)*700/H);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)];sky=(label==10)&(gy<385);assert sky.sum()>10000
 ims=[Image.open(R/f'original-corridor-first-pudong-{row}-holdout-source-private.jpg').convert('RGB').resize((W,H),Image.Resampling.LANCZOS),Image.open(R/f'original-corridor-first-pudong-{row}-prior-actual-private.png').convert('RGB'),Image.open(R/f'original-corridor-first-pudong-{row}-analytic-sky-actual-private.png').convert('RGB')];a,b,c=[np.array(im,np.float32)/255 for im in ims];e=[float(np.mean(abs(a[sky]-v[sky])))for v in (b,c)];yy,xx=np.indices((H,W));water=(yy>340)&(yy<450)&(((xx>100)&(xx<280))|((xx>620)&(xx<820)));ew=[float(np.mean(abs(a[water]-v[water])))for v in (b,c)];out.append(dict(row=row,skyPixels=int(sky.sum()),priorMAE=e[0],candidateMAE=e[1],reductionPct=(e[0]-e[1])/e[0]*100,fixedWaterRegionPixels=int(water.sum()),priorWaterMAE=ew[0],candidateWaterMAE=ew[1],waterReductionPct=(ew[0]-ew[1])/ew[0]*100))
 for j,im in enumerate(ims):
  im.thumbnail((512,320));sheet.paste(im,(j*512,i*338+18));draw.text((j*512+4,i*338+4),str(row)+' '+['source','prior raw','analytic raw'][j],fill='white')
 print(out[-1],flush=True)
sheet.save(R/'CP1265-analytic-dusk-sky-comparison-private.jpg',quality=92);(R/'CP1265-analytic-dusk-sky-metrics-private.json').write_text(json.dumps(out,indent=2))
