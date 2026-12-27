"""Evaluate independently withheld roadside vegetation and fixed image crop after physically grounded trees."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_closing,binary_dilation
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-forward-canopy-near-refined-1892';crop=(465,125,1100,585);W,H=635,460
def green(rgb):
 R,G,B=rgb.transpose(2,0,1);lum=rgb.mean(2);g=(G>=R*.86)&(G>B*1.08)&(G-B>.018)&(lum>.012)&(lum<.58);return binary_closing(g,iterations=2)
rep=[];proof=Image.new('RGB',(W*3,H*3))
for j,i in enumerate([74,78,82]):
 src=Image.open(A/f'{i}-source-private.png').convert('RGB').crop(crop);b=Image.open(O/f'{i}-baseline.png').convert('RGB');c=Image.open(O/f'{i}-candidate.png').convert('RGB');assert src.size==b.size==c.size
 ref=np.asarray(src,float)/255;rg=green(ref);roi=binary_dilation(rg,iterations=4);r={'row':i,'sourceGreenPixels':int(rg.sum()),'variants':{}}
 for k,im in [('baseline',b),('candidate',c)]:
  q=np.asarray(im,float)/255;g=green(q);e=abs(q-ref).mean(2)
  r['variants'][k]={'wholeMAE':float(e.mean()),'sourceGreenRegionMAE':float(e[roi].mean()),'greenIoU':float((g&rg).sum()/max((g|rg).sum(),1)),'greenPixelCount':int(g.sum())}
 rep.append(r)
 for k,img in enumerate([src,b,c]):proof.paste(img,(k*W,j*H))
proof.thumbnail((1600,1300));proof.save('/tmp/cp920-near-refined-comparison.jpg',quality=89)
(O/'canopy-evaluation-public.json').write_text(json.dumps({'limits':'Broad color-class vegetation IoU and fixed source green-region RGB error, not semantic ground truth. Reserve rows not used to fit tree sizes/placements. Existing dynamic street context differs.','rows':rep},indent=2))
for r in rep:print(r['row'],r['variants'])
