"""Broad image occupancy comparison, not correspondence of actual pedestrians."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');i=86;q=next(v for v in json.load(open(R/'northern-west-extended-camera-private.json'))if v['row']==i);assert q['part']=='reserve';names=[f'{q["prefix"]}-reserve{i}-private.jpg',f'south-visible-crowd-broad-{i}-prior-actual-private.png',f'south-visible-crowd-broad-{i}-candidate-actual-private.png'];im=Image.new('RGB',(900,1140),'#222');d=ImageDraw.Draw(im);out={}
for j,n in enumerate(names):
 a=Image.open(R/n).convert('RGB').resize((900,360));im.paste(a,(0,j*380+20));d.text((8,j*380+4),('independent source','prior render','crowd candidate')[j],fill='white');v=np.asarray(a).astype(float)/255;yy,xx=np.mgrid[:360,:900];mask=(xx<200+1.23*(yy-225))&(yy>225)&(xx>5)&(yy<345);gray=v.mean(-1);out[('source','prior','candidate')[j]]=dict(darkFraction=float(((gray<.42)&(gray>.025))[mask].mean()),pixels=int(mask.sum()))
im.save(R/'south-visible-crowd-broad-reserve86-comparison-private.jpg',quality=93);(R/'south-visible-crowd-broad-reserve86-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
