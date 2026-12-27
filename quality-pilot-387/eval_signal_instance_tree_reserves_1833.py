"""Fixed local withheld photo green-region proxy used only in evaluation."""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,binary_erosion
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-tree-instance-fresh-reserves-1833';res=[72,82];crop=[190,130,910,720];W,H=720,590
out={'limits':'Fixed green foliage proxy from two independent local reserve photographs, may include neighboring vegetation. Trees and branch geometry inferred. Same region mask for all variants. No ground movement.','rows':[]}
im=Image.new('RGB',(1080,2*320));draw=ImageDraw.Draw(im)
for k,i in enumerate(res):
 ref=Image.open(O/f'{i}-reference-private.png').convert('RGB');a=np.asarray(ref,float)/255
 r,g,b=a.transpose(2,0,1);mask=(g>r+.012)&(g>b+.021)&(g<.59)&(g>.025);mask=binary_erosion(mask,iterations=1)
 row={'reserve':i,'fixedMaskPixels':int(mask.sum()),'variants':{}}
 for j,lab in enumerate(['reference','baseline','candidate']):
  if lab=='reference':pic=ref
  elif (O/f'{i}-{lab}.png').exists():pic=Image.open(O/f'{i}-{lab}.png').convert('RGB')
  else:continue
  draw.text((j*360+4,k*320+4),f'{i} {lab}',fill='white');im.paste(pic.resize((360,295)),(j*360,k*320+24))
  if j:
   x=np.asarray(pic,float)/255;e=np.abs(x-a);broad=np.abs(gaussian_filter(x,(2,2,0))-gaussian_filter(a,(2,2,0)))
   row['variants'][lab]={'wholeMAE':float(e.mean()),'greenRawMAE':float(e[mask].mean()),'greenBroadMAE':float(broad[mask].mean())}
 out['rows'].append(row)
(O/'tree-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'tree-holdout-comparison-private.jpg',quality=95);print(json.dumps(out,indent=2))

