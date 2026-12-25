"""Compare the missing tower against independent whole-photo views.
Fixed rectangular tower region includes silhouette margins and sky, not only
prior supported pixels. All scores from raw actual renders."""
import numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/south-holdout-469');m=[(188,217,208,263),(171,199,197,245)];rows=[];W=240;H=420;g=Image.new('RGB',(4*W,2*(H+28)),(22,24,30));dr=ImageDraw.Draw(g)
for i,rect in enumerate(m):
 k=f'south-{i}';paths=[p/(k+'-ref.png'),p/'baseline'/(k+'.png'),p/'candidate'/(k+'.png'),p/'spire'/(k+'.png')]
 if not all(f.exists() for f in paths):continue
 imgs=[Image.open(f).convert('RGB').crop(rect) for f in paths];a,b,c,d=[np.asarray(im,dtype='f4')/255 for im in imgs];e=[float(np.abs(a-o).mean()) for o in [b,c,d]];rows.append({'case':k,'referenceFixedRectXYXY':rect,'referencePixels':a.shape[0]*a.shape[1],'baselineRGBMAE':e[0],'priorCandidateRGBMAE':e[1],'spireRGBMAE':e[2],'spireReductionVsPriorCandidate':(e[1]-e[2])/e[1]})
 for j,im in enumerate(imgs):
  y=i*(H+28);dr.text((W*j+10,y+7),['Reserved photograph','Old scene','Southern volumes','Measured spire'][j],fill='white');g.paste(im.resize((W,H),Image.Resampling.BICUBIC),(W*j,y+28))
assert rows;g.save(p/'spire-comparison-private.jpg',quality=92);(p/'spire-evaluation.json').write_text(json.dumps({'completePairs':len(rows),'results':rows,'limits':'Two fully withheld native panorama crops; fixed tower rectangle and margins, actual raw Cycles images.'},indent=2));print(rows)
