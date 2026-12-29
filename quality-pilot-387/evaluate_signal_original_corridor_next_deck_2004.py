"""Actual adjacent regional physical context comparison at the same two
independent source cameras; fixed projected new deck and whole frame masks."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cs={q['row']:q for q in json.load(open(R/'original-corridor-expanded-reference-cameras-private.json'))};D=json.load(open(R/'original-corridor-next-refined-deck-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);V=np.asarray(D['vertices'])@B;faces=np.asarray(D['faces']);out=[];sheet=Image.new('RGB',(1350,500),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((21,27)):
 q=cs[i];assert q['part']=='holdout';src=np.asarray(Image.open(R/f'original-corridor-{i}-holdout-source-private.jpg').convert('RGB')).astype(float)/255;a=np.asarray(Image.open(R/f'original-corridor-refined-{i}-refined-actual-private.png').convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'original-corridor-next-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 v=(V-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[:,:2]/np.maximum(v[:,2,None],.001);mask=Image.new('L',(900,450));g=ImageDraw.Draw(mask)
 for f in faces:
  if np.min(v[f,2])>.25:g.polygon([tuple(t)for t in xy[f]],fill=255)
 M=np.asarray(mask)>0;S=M&(src.mean(-1)>.20)&(src.mean(-1)<.86)&(src.max(-1)-src.min(-1)<.15);o=dict(row=i,neutralGroundPixels=int(S.sum()))
 for key,t in [('newFixedGroundRegion',S),('fullFrame',np.ones_like(M))]:
  e0=float(np.mean(abs(a[t]-src[t])));e1=float(np.mean(abs(b[t]-src[t])));o[key]=dict(priorError=e0,afterError=e1,reduction=1-e1/e0)
 print(o,flush=True);out.append(o)
 for k,(lab,img) in enumerate([('source / independent reserve',src),('prior 79m regional deck',a),('new connected physical region',b)]):
  pic=Image.fromarray(np.uint8(np.clip(img*255,0,255)));sheet.paste(pic.resize((450,225)),(k*450,j*250+20));draw.text((k*450+4,j*250+4),str(i)+' '+lab,fill='white')
sheet.save(R/'original-corridor-next-comparison-private.jpg',quality=93);(R/'original-corridor-next-metrics-private.json').write_text(json.dumps(out,indent=2))
