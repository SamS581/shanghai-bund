"""Actual matched walking view assessment of existing anonymous scans. Use
predeclared positive-depth and ray-supported projected asset bounds; no identity
or source portrait inference. Texture difference is not photorealism proof."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,cv2,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');A=json.loads((R/'visitor-native-detail-route-views-private.json').read_text());D=json.loads((R/'visitor-native-detail-selection-private.json').read_text());names=[D['object']]
for item in A['visibleAssets']:
 if item['object'] not in names:names.append(item['object'])
 if len(names)>=3:break
rows=[];canvas=Image.new('RGB',(1300,1060),'#22262b');draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
for j,i in enumerate((54,58)):
 ims=[Image.open(R/f'northern-visitor-batch-walk-{i}-{tag}-private.png').convert('RGB')for tag in ('prior','native')];a,b=[np.asarray(im,dtype=np.float32)/255 for im in ims];assert a.shape==b.shape==(488,650,3);mask=np.zeros(a.shape[:2],bool)
 for q in A['visibleAssets']:
  if q['sourceIndex']!=i or q['object'] not in names:continue
  x0,y0,x1,y1=q['boundsNormalized'];x0,x1=int(x0*650),int(np.ceil(x1*650));y0,y1=488-int(np.ceil(y1*488)),488-int(y0*488);mask[max(0,y0):min(488,y1),max(0,x0):min(650,x1)]=True
 # Compare actual target-bounds + unchanged outside; no filters access holdout.
 assert mask.any();delta=np.abs(a-b);g=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY)for v in (a,b)];hp=[x-cv2.GaussianBlur(x,(0,0),1.)for x in g];rows.append({'view':j+1,'projectedAssetRegionPixels':int(mask.sum()),'targetRGBMeanChange':float(delta[mask].mean()),'outsideMeanRGBChange':float(delta[~mask].mean()),'priorHighPassRMS':float(np.sqrt(np.mean(hp[0][mask]**2))),'nativeHighPassRMS':float(np.sqrt(np.mean(hp[1][mask]**2))),'pixelsChanged':int(np.any(a!=b,axis=2).sum())})
 for k,im in enumerate(ims):canvas.paste(im,(k*650,j*530+36));draw.text((k*650+14,j*530+8),f'Walking view {j+1} — '+('prior texture cap','native scan tiles')[k],font=font,fill='white')
canvas.save(R/'cp1014-visitor-batch-actual-proof-private.jpg',quality=93);rep={'limits':'Actual matched walking views; projected region includes background, high-pass and changes not evidence of independent human appearance accuracy. Existing static licensed anonymous scans only.','selectedAssets':len(names),'views':rows};(R/'visitor-native-batch-walk-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
