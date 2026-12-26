"""Same actual calibrated source appearance reserve and prior direct-patch
and seamless geometry/material renders. Fixed masks; no reserve fitting."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'raffles-seamless-1318-actual';b=p/'raffles-day-1295-actual';r=p/'north-context-mapillary-1214/aia-raffles-day-1287/day-actual-ref-1295';fs=[r/'ref-undistorted.png',b/'source-holdout-base-oidn.png',b/'source-holdout-nativeDay-oidn.png',d/'source-holdout-seamless-oidn.png'];ims=[Image.open(f).convert('RGB') for f in fs];A=[np.asarray(x,'f4')/255 for x in ims];names=['base','directPatch','seamless'];rows={}
for n in ['east','west']:
 M=np.array(Image.open(r/(n+'-visible-mask.png')))>0;rows[n]={'pixels':int(M.sum()),'MAE':{name:float(abs(a[M]-A[0][M]).mean()) for name,a in zip(names,A[1:])}}
proof=Image.new('RGB',(1600,800),'#222');dr=ImageDraw.Draw(proof)
for i,im in enumerate(ims):
 c=im.crop((330,0,585,265));c.thumbnail((400,370));c=c.resize((min(398,c.width*2),min(370,c.height*2)));proof.paste(c,(i*400,0));dr.text((i*400+4,372),['whole reserve crop','prior physical','direct source patch','seamless physical'][i],fill='white')
for i,f in enumerate([b/'walk-day-nativeDay-oidn.png',d/'walk-day-seamless-oidn.png']):
 if f.exists():
  im=Image.open(f);im.thumbnail((800,390));proof.paste(im,(800*i,400));dr.text((800*i+4,775),['prior direct source day walk','seamless actual day walk'][i],fill='white')
proof.save(d/'comparison-1318-private.jpg',quality=94);(d/'evaluation-1318-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual same camera physical differences. Outside-route street not modeled; held-out color used only for evaluation. Two novel walk positions visually checked.'},indent=2));print(rows)
