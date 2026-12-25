"""Independent comparison of mature tree analogue against frozen reference
foliage mask; same physical geometry/textures except shared tree asset."""
import numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/south-holdout-469');rows=[];g=Image.new('RGB',(1536,1080),(22,24,30));dr=ImageDraw.Draw(g)
for i in range(2):
 k=f'south-{i}';paths=[p/(k+'-ref.png'),p/'mature-tree'/(k+'.png'),p/'measured-canopy'/(k+'.png')]
 if not all(f.exists() for f in paths):continue
 im=[Image.open(f).convert('RGB') for f in paths];a,b,c=[np.asarray(x,dtype='f4')/255 for x in im];m=np.asarray(Image.open(p/(k+'-foliage-mask.png')).convert('L'))>127
 e0=float(np.abs(a-b)[m].mean());e1=float(np.abs(a-c)[m].mean());rows.append({'case':k,'maskPixels':int(m.sum()),'baselineRGBMAE':e0,'candidateRGBMAE':e1,'relativeReduction':(e0-e1)/e0,'allFrameBaselineRGBMAE':float(np.abs(a-b).mean()),'allFrameCandidateRGBMAE':float(np.abs(a-c).mean())})
 for j,x in enumerate(im):
  dr.text((j*512+10,i*540+7),['Reserved photo','Mature tree same envelope','Measured canopy envelope'][j],fill='white');g.paste(x,(j*512,i*540+28))
assert rows;g.save(p/'measured-canopy-comparison-private.jpg',quality=90);(p/'measured-canopy-evaluation.json').write_text(json.dumps({'completePairs':len(rows),'results':rows,'limits':'Static foliage mask from independent reserved panorama; actual render. Tree species and shape remain analogues.'},indent=2));print(rows)
