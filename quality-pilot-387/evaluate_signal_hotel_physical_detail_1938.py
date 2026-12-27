"""Independent three-photo crop evaluation, no used-in-fit colors, same-camera raw renders.
Source masks only define assessment regions; no candidate tuning to these masks.
"""
from pathlib import Path
from PIL import Image, ImageDraw
import json,numpy as np
from scipy.ndimage import gaussian_filter,sobel
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-hotel-material-reserve-1937';O=J/'signal-hotel-physical-detail-1937';R=json.load(open(O/'hotel-physical-detail-public.json'));x0,y0,x1,y1=R['crop']
# Conservative predeclared visible masonry polygons in ORIGINAL 1100x850 image.
# Exclude vegetation and sky, no pixels used for training.
poly={66:[(876,16),(928,0),(1099,0),(1099,183),(1010,197),(879,234)],68:[(909,0),(1099,0),(1099,158),(1018,197),(912,224)],69:[(925,0),(1099,0),(1099,175),(1022,211),(927,226)]}
rep={'limits':'Unseen original full photos; masks define conservative masonry evaluation, no fitting or optimization against them. Actual raw renders compare fixed source camera; heldout source may have exposure differences. Relative color and structural-gradient error are not sole photorealism standards.','views':[]}
def grad(a):
 q=a@np.array([.2126,.7152,.0722]);q=gaussian_filter(q,.75);return np.stack([sobel(q,0),sobel(q,1)],-1)
for i in [66,68,69]:
 src=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB').crop((x0,y0,x1,y1)),dtype=float)/255.
 b=np.asarray(Image.open(O/f'{i}-baseline.png').convert('RGB'),dtype=float)/255.;c=np.asarray(Image.open(O/f'{i}-candidate.png').convert('RGB'),dtype=float)/255.
 assert src.shape==b.shape==c.shape,(src.shape,b.shape,c.shape)
 m=Image.new('L',(x1-x0,y1-y0));ImageDraw.Draw(m).polygon([(x-x0,y-y0)for x,y in poly[i]],fill=255);m=np.asarray(m)>0
 def stat(x):
  return {'wholeRGBMAE':float(np.abs(x-src).mean()),'masonryRGBMAE':float(np.abs(x-src)[m].mean()),'masonryGradientMAE':float(np.abs(grad(x)-grad(src))[m].mean())}
 base=stat(b);cand=stat(c);row={'row':i,'masonryPixels':int(m.sum()),'baseline':base,'candidate':cand,'improvementPct':{k:100*(base[k]-cand[k])/max(base[k],1e-9)for k in base}}
 rep['views'].append(row)
(O/'hotel-physical-detail-independent-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
