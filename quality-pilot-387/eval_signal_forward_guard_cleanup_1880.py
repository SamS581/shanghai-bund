"""Compare actual reserved forward render crops with fixed source-region proxies.
Crowds are dynamic and excluded where possible by fixed dock/water polygons; not a photorealism claim."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';B=J/'signal-forward-visual-context-1876';O=J/'signal-forward-guard-cleanup-1879';crop=(0,400,1100,850);W,H=1100,450
# Boat/landing rectangles from source images before the candidate, constrained to directly visible scenery.
polys={
 74:{'boat':[(130,490),(320,488),(363,506),(312,555),(133,564)],'rail':[(0,676),(97,636),(220,563),(325,527),(333,554),(222,585),(95,670),(0,720)]},
 76:{'boat':[(87,493),(308,487),(352,505),(299,565),(87,579)],'rail':[(0,663),(78,631),(210,568),(313,530),(323,556),(208,597),(78,663),(0,706)]},
 78:{'boat':[(48,501),(320,489),(357,512),(275,570),(48,590)],'rail':[(0,684),(153,601),(264,559),(333,524),(341,552),(268,587),(154,630),(0,716)]}
}
rows=[];proof=Image.new('RGB',(W*3,H*3))
for j,i in enumerate([74,76,78]):
 src=Image.open(A/f'{i}-source-private.png').convert('RGB').crop(crop);base=Image.open(B/f'{i}-baseline.png').convert('RGB');cand=Image.open(O/f'{i}-cleanup.png').convert('RGB');assert src.size==base.size==cand.size,(src.size,base.size,cand.size)
 m={}
 for k,p in polys[i].items():
  img=Image.new('L',(W,H));ImageDraw.Draw(img).polygon([(x,y-crop[1])for x,y in p],fill=255);m[k]=np.array(img)>0
 m['whole']=np.ones((H,W),bool)
 ref=np.asarray(src,dtype=float)/255;row={'row':i,'fixedProxyPixels':{k:int(v.sum())for k,v in m.items()},'variants':{}}
 for k,im in [('baseline',base),('candidate',cand)]:
  e=np.abs(np.asarray(im,dtype=float)/255-ref).mean(2);row['variants'][k]={lab:float(e[mask].mean())for lab,mask in m.items()}
 rows.append(row)
 for k,im in enumerate([src,base,cand]):proof.paste(im,(W*k,H*j))
proof.thumbnail((1800,950));proof.save('/tmp/cp917-forward-cleanup-comparison.jpg',quality=91)
(O/'guard-cleanup-eval-public.json').write_text(json.dumps({'limits':'Same source camera and fixed manually preselected boat/rail proxy regions. These include occlusion and may contain some dynamic bodies; do not infer survey accuracy.','rows':rows},indent=2))
for q in rows:print(q['row'],{k:round(100*(1-q['variants']['candidate'][k]/v),2)for k,v in q['variants']['baseline'].items()})
