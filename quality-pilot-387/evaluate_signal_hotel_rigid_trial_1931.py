"""Independent four-photo crop evaluation, no used-in-fit colors, same-camera raw renders.
Source masks only define assessment regions; no candidate tuning to these masks.
"""
from pathlib import Path
from PIL import Image, ImageDraw
import json,numpy as np
from scipy.ndimage import gaussian_filter,sobel
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-hotel-independent-source-1918';O=J/'signal-hotel-rigid-trial-1931';R=json.load(open(O/'hotel-rigid-render-public.json'));x0,y0,x1,y1=R['crop']
# Conservative predeclared visible masonry polygons in ORIGINAL 1100x850 image.
# Exclude vegetation and sky, no pixels used for training.
poly={62:[(880,8),(930,0),(1099,0),(1099,172),(1010,204),(879,300)],
64:[(856,28),(900,0),(1099,0),(1099,180),(1000,208),(865,269)],
70:[(948,0),(1099,0),(1099,180),(1007,233),(948,285)],
72:[(975,0),(1099,0),(1099,190),(1019,242),(976,277)]}
rep={'limits':'Unseen original full photos; masks define conservative masonry evaluation, no fitting or optimization against them. Actual raw renders compare fixed source camera; heldout source may have exposure differences. Relative color and structural-gradient error are not sole photorealism standards.','views':[]}
def grad(a):
 q=a@np.array([.2126,.7152,.0722]);q=gaussian_filter(q,.75);return np.stack([sobel(q,0),sobel(q,1)],-1)
for i in [62,64,70,72]:
 src=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB').crop((x0,y0,x1,y1)),dtype=float)/255.
 b=np.asarray(Image.open(O/f'{i}-baseline.png').convert('RGB'),dtype=float)/255.;c=np.asarray(Image.open(O/f'{i}-candidate.png').convert('RGB'),dtype=float)/255.
 assert src.shape==b.shape==c.shape,(src.shape,b.shape,c.shape)
 m=Image.new('L',(x1-x0,y1-y0));ImageDraw.Draw(m).polygon([(x-x0,y-y0)for x,y in poly[i]],fill=255);m=np.asarray(m)>0
 def stat(x):
  return {'wholeRGBMAE':float(np.abs(x-src).mean()),'masonryRGBMAE':float(np.abs(x-src)[m].mean()),'masonryGradientMAE':float(np.abs(grad(x)-grad(src))[m].mean())}
 base=stat(b);cand=stat(c);row={'row':i,'masonryPixels':int(m.sum()),'baseline':base,'candidate':cand,'improvementPct':{k:100*(base[k]-cand[k])/max(base[k],1e-9)for k in base}}
 rep['views'].append(row)
(O/'hotel-rigid-independent-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
