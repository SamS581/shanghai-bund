"""Actual oblique holdout evaluation against CC0 reference. Fixed polygons
taken only from independent photo. No fit to candidate. Subject to camera
registration/field-of-view, weather, and scene-object mismatch."""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
import numpy as np,json
p=Path('quality-pilot-387');d=p/'hsbc-native-day-845-actual';ref=Image.open(p/'hsbc-native-day-838/HSBC Building, Shanghai 20250501-3.jpg').convert('RGB').resize((900,600),Image.Resampling.LANCZOS);ref.save(d/'reference-private.png')
R=np.asarray(ref).astype('f4')/255
# Regions on actual source only: masonry/flank excluding lower transient
# lamps and people, central colonnade separately. No sky, no clock tower.
polys={'leftFlank':[(140,155),(505,306),(506,439),(114,370)],'rightFlank':[(647,364),(744,406),(748,500),(641,470)],'colonnade':[(510,317),(637,359),(637,476),(510,448)],'upperWall':[(138,72),(397,161),(496,222),(491,273),(133,122)]}
masks={}
for k,poly in polys.items():
 im=Image.new('L',ref.size);ImageDraw.Draw(im).polygon(poly,fill=255);masks[k]=binary_erosion(np.asarray(im)>0,iterations=3)
allMask=np.logical_or.reduce(list(masks.values()));masks['fixedFacadeCombined']=allMask
result={}
for label in ['baseline','native843']:
 im=np.asarray(Image.open(d/(label+'-oidn.png')).convert('RGB')).astype('f4')/255;e=np.abs(im-R)
 result[label]={k:float(e[v].mean()) for k,v in masks.items()};result[label]['whole']=float(e.mean())
result['changePercent']={k:100*(1-result['native843'][k]/result['baseline'][k]) for k in result['baseline']}
result['maskPixels']={k:int(v.sum()) for k,v in masks.items()};result['limitations']='CC0 independent oblique street-level image held out from texture colors. Estimated camera calibration 13.92px reserved median at 1500 px; substantial residual framing mismatch, daylight and moving-object changes. Masked native pixels imperfect, not a photoreal score or exact geometric ground truth.'
(d/'evaluation-public.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
im=Image.new('L',ref.size);ImageDraw.Draw(im)
Image.fromarray(np.uint8(allMask)*255).save(d/'fixed-facade-mask-private.png')
panel=Image.new('RGB',(1800,1240),(22,22,22));dr=ImageDraw.Draw(panel)
for i,(label,img) in enumerate([('INDEPENDENT ACTUAL PHOTO',ref),('EARLIER PHYSICAL RENDER',Image.open(d/'baseline-oidn.png')),('NATIVE FACADE + SIX PHYSICAL COLUMNS',Image.open(d/'native843-oidn.png'))]):
 x=i%2*900;y=i//2*620;panel.paste(img,(x,y));dr.text((x+10,y+603),label,fill='white')
panel.save(d/'oblique-comparison.jpg',quality=94)
