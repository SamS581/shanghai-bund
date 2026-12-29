"""Actual matching fixed camera comparisons for improved regional physical
pilot. Ground and rail regions use candidate physical projections fixed
before reading candidate pixels. No region is refitted to improve scores."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cs={q['row']:q for q in json.load(open(R/'original-corridor-expanded-reference-cameras-private.json'))};D=json.load(open(R/'original-corridor-refined-deck-private.json'));P=json.load(open(R/'original-corridor-pier-triangulation-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
V=np.asarray(D['vertices'])@B;rail=np.asarray(D['rail']);faces=np.asarray(D['faces']);out=[];sheet=Image.new('RGB',(1350,1000),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((9,15,21,27)):
 q=cs[i];assert q['part']=='holdout';src=np.asarray(Image.open(R/f'original-corridor-{i}-holdout-source-private.jpg').convert('RGB')).astype(float)/255
 old=R/f'original-corridor-pilot-{i}-candidate-actual-private.png' if i in (9,15) else R/f'original-corridor-refined-{i}-oldpilot-actual-private.png';a=np.asarray(Image.open(old).convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'original-corridor-refined-{i}-refined-actual-private.png').convert('RGB')).astype(float)/255
 def project(w):
  v=(w-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[:,:2]/np.maximum(v[:,2,None],.001);return xy,v[:,2]
 xy,z=project(V);mask=Image.new('L',(900,450));g=ImageDraw.Draw(mask)
 for f in faces:
  if np.min(z[f])>.25:g.polygon([tuple(t)for t in xy[f]],fill=255)
 M=np.asarray(mask)>0;S=M&(src.mean(-1)>.20)&(src.mean(-1)<.86)&(src.max(-1)-src.min(-1)<.15)
 # Project modeled rail prism and fitted lamp shafts/stone piers. This is
 # a geometrically fixed comparison region, not a pure semantic rail mask.
 A=Image.new('L',(900,450));d=ImageDraw.Draw(A)
 xy0,z0=project(rail@B);xy1,z1=project((rail+[0,0,1.10])@B)
 for k in range(len(rail)-1):
  if min(z0[k],z0[k+1],z1[k],z1[k+1])>.35:d.polygon([tuple(xy0[k]),tuple(xy0[k+1]),tuple(xy1[k+1]),tuple(xy1[k])],fill=255)
 for p in P:
  a0=np.asarray(p['base']['world']);b0=np.asarray(p['shade']['world']);xyc,zc=project(np.asarray([a0-[0,0,1.15],a0,b0+[0,0,.4]])@B)
  if zc.min()>.35:
   width=max(3,int(q['focalPx']*.40/zc[0]));d.line([tuple(x)for x in xyc],fill=255,width=width)
 T=binary_dilation(np.asarray(A)>0,iterations=5);o=dict(row=i,neutralGroundPixels=int(S.sum()),railFixtureRegionPixels=int(T.sum()))
 for key,t in [('fixedNeutralGround',S),('railFixtureRegion',T),('fullFrame',np.ones_like(M))]:
  e0=float(np.mean(abs(a[t]-src[t])));e1=float(np.mean(abs(b[t]-src[t])));o[key]=dict(priorError=e0,afterError=e1,reduction=1-e1/e0)
 print(o,flush=True);out.append(o)
 for k,(lab,img) in enumerate([('source / independent reserve',src),('prior 40m-textured pilot',a),('refined curved physical candidate',b)]):
  pic=Image.fromarray(np.uint8(np.clip(img*255,0,255)));sheet.paste(pic.resize((450,225)),(k*450,j*250+20));draw.text((k*450+4,j*250+4),str(i)+' '+lab,fill='white')
sheet.save(R/'original-corridor-refined-reserve-comparison-private.jpg',quality=93);(R/'original-corridor-refined-reserve-metrics-private.json').write_text(json.dumps(out,indent=2))
