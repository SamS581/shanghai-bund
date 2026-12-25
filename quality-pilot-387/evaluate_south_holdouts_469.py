"""Compare independent whole-photo southern building mask against actual raster renders.
No candidate tuning using these two fixed masks."""
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
d=Path('quality-pilot-387/south-holdout-469');rows=json.load(open(d/'cases.json'));out=[];grid=Image.new('RGB',(3*512,2*(512+35)),(27,29,35));draw=ImageDraw.Draw(grid)
for i,q in enumerate(rows):
 k=q['key'];paths=[d/(k+'-ref.png'),d/'baseline'/(k+'.png'),d/'candidate'/(k+'.png')]
 if not all(x.exists() for x in paths):continue
 imgs=[Image.open(f).convert('RGB').resize((512,512)) for f in paths];a,b,c=[np.asarray(x,dtype='f4')/255. for x in imgs];m=np.asarray(Image.open(d/(k+'-mask.png')).convert('L'))>127;assert m.sum()==q['maskPixels'];base=float(np.abs(a-b)[m].mean());cand=float(np.abs(a-c)[m].mean())
 mask=np.uint8(m)*255
 for j,im in enumerate(imgs):
  grid.paste(im,(512*j,(512+35)*i+35));draw.text((512*j+10,(512+35)*i+8),['Reserved photograph','Previous physical scene','Southern city candidate'][j],fill='white')
 out.append({'case':k,'maskPixels':int(m.sum()),'baselineRGBMAE':base,'candidateRGBMAE':cand,'relativeReduction':(base-cand)/base,'fullFrameBaselineRGBMAE':float(np.abs(a-b).mean()),'fullFrameCandidateRGBMAE':float(np.abs(a-c).mean())})
if not out:raise RuntimeError('No complete render pairs')
grid.save(d/'comparison-private.jpg',quality=90);(d/'evaluation.json').write_text(json.dumps({'independentWholePhotoPairs':len(out),'results':out,'limits':'Fixed far-building pixels from reserved photos; actual Cycles renders. Not an all-static or all-angles realism score.'},indent=2));print(out)
