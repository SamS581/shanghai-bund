"""Actual west landward candidate vs previous refined deck, fixed source/
geometry masks and whole frame. The support masks are not semantic ground
truth. No candidate-dependent mask thresholds."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cs={q['row']:q for q in json.load(open(R/'original-corridor-west-reserve-reference-cameras-private.json'))};D=json.load(open(R/'original-corridor-landward-extension-private.json'));H=json.load(open(R/'original-corridor-hedge-fit-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);V=np.asarray(D['vertices'])@B;faces=np.asarray(D['faces']);front=np.asarray(H['front']);out=[];sheet=Image.new('RGB',(1350,1000),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((9,15,21,27)):
 q=cs[i];assert q['part']=='holdout';src=np.asarray(Image.open(R/f'original-corridor-west-{i}-holdout-source-private.jpg').convert('RGB')).astype(float)/255;a=np.asarray(Image.open(R/f'original-corridor-landward-{i}-prior-actual-private.png').convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'original-corridor-landward-{i}-candidate-actual-private.png').convert('RGB')).astype(float)/255
 def projection(w):
  v=(w-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[:,:2]/np.maximum(v[:,2,None],.001);return xy,v[:,2]
 xy,z=projection(V);mask=Image.new('L',(900,450));g=ImageDraw.Draw(mask)
 for f in faces:
  if np.min(z[f])>.25:g.polygon([tuple(t)for t in xy[f]],fill=255)
 M=np.asarray(mask)>0;S=M&(src.mean(-1)>.15)&(src.mean(-1)<.86)&(src.max(-1)-src.min(-1)<.18)
 A=Image.new('L',(900,450));d=ImageDraw.Draw(A);xy0,z0=projection(front@B);xy1,z1=projection((front+[0,0,H['heightM']])@B)
 for k in range(len(front)-1):
  if min(z0[k],z0[k+1],z1[k],z1[k+1])>.35:d.polygon([tuple(xy0[k]),tuple(xy0[k+1]),tuple(xy1[k+1]),tuple(xy1[k])],fill=255)
 T=binary_dilation(np.asarray(A)>0,iterations=6);o=dict(row=i,neutralExtensionPixels=int(S.sum()),hedgeRegionPixels=int(T.sum()))
 for key,t in [('fixedNeutralExtension',S),('hedgeRegion',T),('fullFrame',np.ones_like(M))]:
  e0=float(np.mean(abs(a[t]-src[t]))) if t.any() else None;e1=float(np.mean(abs(b[t]-src[t]))) if t.any() else None;o[key]=dict(priorError=e0,afterError=e1,reduction=1-e1/e0 if e0 else None)
 print(o,flush=True);out.append(o)
 for k,(lab,img) in enumerate([('source / independent reserve',src),('prior refined deck',a),('landward hedge and bench candidate',b)]):
  pic=Image.fromarray(np.uint8(np.clip(img*255,0,255)));sheet.paste(pic.resize((450,225)),(k*450,j*250+20));draw.text((k*450+4,j*250+4),str(i)+' '+lab,fill='white')
sheet.save(R/'original-corridor-landward-reserve-comparison-private.jpg',quality=93);(R/'original-corridor-landward-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))
