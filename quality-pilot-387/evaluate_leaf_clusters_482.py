"""Three frozen whole-photo foliage and static-region comparisons of measured
additional canopy objects. All errors use actual raw renderer images."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/canopy-holdout-479');rows=json.load(open(p/'cases.json'));out=[];g=Image.new('RGB',(3*512,len(rows)*540),(22,24,30));dr=ImageDraw.Draw(g)
for i,q in enumerate(rows):
 k=q['key'];paths=[p/(k+'-ref.png'),p/'candidate'/(k+'.png'),p/'leaf-cluster'/(k+'.png')]
 if not all(f.exists() for f in paths):continue
 im=[Image.open(f).convert('RGB').resize((512,512),Image.Resampling.BILINEAR) for f in paths];a,b,c=[np.asarray(x,dtype='f4')/255 for x in im];m=np.asarray(Image.open(p/(k+'-mask.png')))>127;s=np.asarray(Image.open(p/(k+'-static-mask.png')))>127
 e0=float(np.abs(a-b)[m].mean());e1=float(np.abs(a-c)[m].mean());e2=float(np.abs(a-b)[s].mean());e3=float(np.abs(a-c)[s].mean());out.append({'case':k,'foliagePixels':int(m.sum()),'staticPixels':int(s.sum()),'baselineFoliageRGBMAE':e0,'candidateFoliageRGBMAE':e1,'foliageRelativeReduction':(e0-e1)/e0,'baselineStaticRGBMAE':e2,'candidateStaticRGBMAE':e3,'staticRelativeReduction':(e2-e3)/e2})
 for j,x in enumerate(im):
  dr.text((j*512+10,i*540+7),['Reserved photo','Measured trees','Measured leaf clusters'][j],fill='white');g.paste(x,(j*512,i*540+28))
assert out;g.save(p/'leaf-cluster-comparison-private.jpg',quality=88);(p/'leaf-cluster-evaluation.json').write_text(json.dumps({'completePairs':len(out),'results':out,'limits':'Three fully withheld panoramas with static/vegetation masks; true rendered RGB, no claim of exact branches or all-angles realism.'},indent=2));print(out)
