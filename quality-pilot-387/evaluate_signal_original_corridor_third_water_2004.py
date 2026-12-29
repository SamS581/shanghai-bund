"""Fixed source-water mask comparison for the third regional segment.
The coordinates are private source annotations loaded at execution. No
holdout colors are used to build the water material."""
from pathlib import Path
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter,binary_erosion
import numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Q=json.load(open(R/'original-corridor-third-water-reserve-rois-private.json'))
out=[];sheet=Image.new('RGB',(1350,500),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((61,72)):
 src=np.asarray(Image.open(R/f'original-corridor-{i}-holdout-source-private.jpg').convert('RGB'),float)/255
 a=np.asarray(Image.open(R/f'original-corridor-third-sky-water-v2-{i}-actual-private.png').convert('RGB'),float)/255
 b=np.asarray(Image.open(R/f'original-corridor-third-water-v3-{i}-actual-private.png').convert('RGB'),float)/255
 mask=Image.new('L',(src.shape[1],src.shape[0]));ImageDraw.Draw(mask).polygon([tuple(x) for x in Q[str(i)]],fill=255);m=binary_erosion(np.asarray(mask)>0,iterations=4)
 p0=float(abs(src[m]-a[m]).mean());p1=float(abs(src[m]-b[m]).mean());hp=lambda v:float((v.mean(-1)-gaussian_filter(v.mean(-1),2.5))[m].std())
 out.append(dict(row=i,pixels=int(m.sum()),priorError=p0,afterError=p1,reduction=1-p1/p0,referenceHighpass=hp(src),priorHighpass=hp(a),afterHighpass=hp(b)))
 for k,(lab,img) in enumerate([('Independent source',src),('Prior v2',a),('Nonperiodic v3 trial',b)]):
  sheet.paste(Image.fromarray(np.uint8(np.clip(img*255,0,255))).resize((450,225)),(k*450,j*250+20));draw.text((k*450+5,j*250+3),f'{i} {lab}',fill='white')
sheet.save(R/'original-corridor-third-water-v3-comparison-private.jpg',quality=93)
(R/'original-corridor-third-water-v3-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
