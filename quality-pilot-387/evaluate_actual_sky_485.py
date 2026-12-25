"""Actual physical renderer A/B on fixed unobstructed top sky regions,
same corrected city and viewer calibration. Check broader static regions too."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/west-landmarks-holdout-483');rows=[];g=Image.new('RGB',(1536,1080),(25,27,32));dr=ImageDraw.Draw(g)
for i,k in enumerate(['customs-0','hsbc-0']):
 paths=[p/(k+'-ref.png'),p/'candidate'/(k+'.png'),p/'global-sky'/(k+'.png')]
 if not all(f.exists() for f in paths):continue
 im=[Image.open(f).convert('RGB').resize((512,512),Image.Resampling.BILINEAR) for f in paths];a,b,c=[np.asarray(x,dtype='f4')/255 for x in im];mask=np.zeros((512,512),bool);mask[10:115,10:502]=1
 e0=float(np.abs(a-b)[mask].mean());e1=float(np.abs(a-c)[mask].mean());whole0=float(np.abs(a-b).mean());whole1=float(np.abs(a-c).mean());rows.append({'case':k,'fixedSkyPixels':int(mask.sum()),'baselineSkyMAE':e0,'globalSkyMAE':e1,'skyRelativeReduction':(e0-e1)/e0,'fullFrameBaselineMAE':whole0,'fullFrameGlobalMAE':whole1})
 for j,x in enumerate(im):
  dr.text((j*512+10,i*540+7),['Reserved photo','Prior fixed sky','Global route sky'][j],fill='white');g.paste(x,(j*512,i*540+28))
assert rows;g.save(p/'global-sky-comparison-private.jpg',quality=87);(p/'global-sky-evaluation.json').write_text(json.dumps({'completePairs':len(rows),'results':rows,'limits':'Actual corrected geometry and same camera, only environment changes; upper unobstructed sky region.'},indent=2));print(rows)
