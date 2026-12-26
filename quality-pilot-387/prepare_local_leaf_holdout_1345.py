"""Predeclare a fixed static tree-region mask on one public independent
appearance reserve, plus a green submask for color. Other three public views
do not show enough local mature trees, so do not claim multiple holdouts."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np,cv2
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-original-foliage-1341');d=p/'refs-1345';d.mkdir(exist_ok=True);Q=json.load(open('private-day-holdout/manifest.json'))['views'];q=Q[0];assert q['role']=='holdout' and q['provenance']=='public'
im=Image.open(Path('private-day-holdout/holdout/images')/q['name']).convert('RGB').resize((768,576),Image.Resampling.LANCZOS);im.save(d/'held-00-ref.png');R=np.asarray(im,'f4')/255
# Coordinates at 384x288 for tree-only left side, fixed before rendering.
poly=[(0,47),(18,46),(32,65),(48,77),(59,95),(75,111),(91,123),(106,139),(93,153),(0,159)]
m=Image.new('L',im.size);ImageDraw.Draw(m).polygon([(2*x,2*y) for x,y in poly],fill=255)
a=np.asarray(m)>0;g=a&(R[:,:,1]>R[:,:,0]*.97)&(R[:,:,1]>R[:,:,2]*1.13)&(R[:,:,1]-R[:,:,2]>.018)&(R.mean(2)<.49);g=cv2.erode(g.astype('u1'),np.ones((3,3),'u1'))>0
m.save(d/'held-00-tree-region.png');Image.fromarray(g.astype('u1')*255).save(d/'held-00-green-interior.png')
(d/'mask-1345-public.json').write_text(json.dumps({'fullTreeRegionPixels':int(a.sum()),'greenInteriorPixels':int(g.sum()),'captureRole':'public whole-photo appearance reserve','limits':'One independent mature-tree view only; fixed masks are evaluation only, no heldout colors used to derive candidate.'},indent=2))
