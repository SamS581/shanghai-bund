"""Summarize all six independent actual dusk holdouts and make proof montage.
No reference or holdout color used in geometry/materials."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'skyline-route-527-actual';q=[v for v in json.load(open(d/'evaluation.json'))['views'] if 'route-smooth-virtual-water' in v]
assert len(q)==6,len(q)
bb=np.array([r['base']['buildingMAE'] for r in q]);cc=np.array([r['route-smooth-virtual-water']['buildingMAE'] for r in q]);wb=np.array([r['base']['waterRectangleMAE'] for r in q]);wc=np.array([r['route-smooth-virtual-water']['waterRectangleMAE'] for r in q]);s={'actualWholePhotoHoldouts':q,'meanBuildingErrorReduction':float(1-cc.mean()/bb.mean()),'meanWaterRectangleErrorReduction':float(1-wc.mean()/wb.mean()),'buildingImprovedCount':int((cc<bb).sum()),'waterImprovedCount':int((wc<wb).sum()),'selection':'Smooth local virtual proxy selected as dusk distant quality experiment only, source coverage route-wide, six actual heldouts and structural eye-height transition tested. Existing physical city fallback and alternate modes retained. Foreground and overall realism still incomplete.','limits':'Metrics are fixed region; some water reflections/occlusions remain imperfect. This is view-dependent distant appearance, not a globally static surveyed 3D city, and not a verified realtime build.'}
(d/'smooth-route-selection-539.json').write_text(json.dumps(s,indent=2))
g=Image.new('RGB',(1536,6*540),(20,23,27));dr=ImageDraw.Draw(g)
for j,v in enumerate(q):
 k=v['case']
 for i,(label,f) in enumerate([('WITHHELD REAL PHOTO',p/'skyline-holdouts-506'/(k+'.png')),('PRIOR PHYSICAL SCENE',p/'skyline-actual-506'/(k+'-base.png')),('SMOOTH LOCAL CITY + WATER',d/(k+'-route-smooth-virtual-water.png'))]):
  y=j*540;dr.text((i*512+8,y+10),k+' | '+label,fill='white');g.paste(Image.open(f).convert('RGB').resize((512,512),Image.Resampling.LANCZOS),(i*512,y+28))
g.save(d/'six-smooth-comparison-private.jpg',quality=94);print({k:v for k,v in s.items() if k!='actualWholePhotoHoldouts'})
