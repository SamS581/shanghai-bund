"""Fixed source-defined independent water evaluation for the added warm-white band.
No source data feeds back into the fit. Pixel regions in expected bearing and
static image-space water band report color error and possible unrelated change.
"""
import json,sys,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.loads((R/'original-corridor-middle-pudong-holdout-cameras-private.json').read_text())};D=json.loads((R/'original-corridor-middle-white-water-reflection-fit-private.json').read_text());assert D['accepted'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rows=[int(x)for x in sys.argv[1:]] or [72,85];out=[];sheet=Image.new('RGB',(1650,len(rows)*370),'#222');draw=ImageDraw.Draw(sheet)
for j,row in enumerate(rows):
 q=C[row];assert q['part']=='holdout';src=Image.open(R/f'original-corridor-middle-pudong-{row}-holdout-source-private.jpg').convert('RGB').resize((880,560),Image.Resampling.LANCZOS);prior=Image.open(R/f'original-corridor-middle-pudong-{row}-prior-actual-private.png').convert('RGB');new=Image.open(R/f'original-corridor-middle-pudong-{row}-warm-white-water-actual-private.png').convert('RGB');a,b,c=[np.array(im,np.float32)/255 for im in (src,prior,new)];W,H=src.size;x,y=np.meshgrid((np.arange(W)+.5)*1100/W,(np.arange(H)+.5)*700/H);d=np.stack([(x-q['principal'][0])/q['focalPx'],(y-q['principal'][1])/q['focalPx'],np.ones_like(x)],-1)@np.asarray(q['cameraFrame'])@B.T;d=d[...,:2]/np.linalg.norm(d[...,:2],axis=-1,keepdims=True);O=B@np.asarray(q['cameraLocalM']);w=np.asarray(D['apparentEmitterXY'])-O[:2];w/=np.linalg.norm(w);ang=np.arccos(np.clip((d*w).sum(-1),-1,1));water=(y>=425)&(y<=560);band=water&(ang<1.4*D['bandSpreadRad']);lum=a.mean(-1);base=np.median(lum[:,int(W*.39):int(W*.56)],axis=1)[:,None];white=band&(lum>base+.055)&(a[:,:,0]-a[:,:,1]<.12)&(a[:,:,1]-a[:,:,0]<.10)&(a[:,:,0]-a[:,:,2]<.20);pink=water&(a[:,:,0]-a[:,:,1]>.18)&(a[:,:,2]-a[:,:,1]>.035);e0=np.abs(a-b).mean(-1);e1=np.abs(a-c).mean(-1);rec=dict(row=row)
 for k,m in [('fixedBearingWaterBand',band),('whiteSourcePixels',white),('otherWater',water&~band),('pinkSourcePixels',pink),('wholeFrame',np.ones((H,W),bool))]:
  n=int(m.sum());rec[k]={'pixels':n}
  if n>=100:
   v0=float(e0[m].mean());v1=float(e1[m].mean());rec[k].update(priorMAE=v0,newMAE=v1,reductionPct=100*(1-v1/v0))
 out.append(rec);print(rec,flush=True)
 for k,(n,im) in enumerate(zip(['withheld source','prior physical actual','warm-white reflection actual'],[src,prior,new])):
  xx=k*550;yy=j*370;draw.text((xx+5,yy+5),f'{row} {n}',fill='white');sheet.paste(im.resize((550,350)),(xx,yy+20))
sheet.save(R/'original-corridor-middle-warm-white-water-ab-comparison-private.jpg',quality=92);(R/'original-corridor-middle-warm-white-water-ab-metrics-private.json').write_text(json.dumps(out,indent=2))
