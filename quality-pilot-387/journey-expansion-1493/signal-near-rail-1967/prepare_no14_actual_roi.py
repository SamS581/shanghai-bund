"""Freeze actual source matched pixel masks before either actual render."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_dilation,binary_erosion
P=Path.cwd()
prefix=(P/'prepare_no14_direct_dusk_source.py').read_text().split("col,gate,rows=sample('train')")[0];exec(compile(prefix,'prepare_no14_direct_dusk_source.py','exec'))
E=np.load(P/'no14-direct-dusk-native-world-private.npz');assert np.array_equal(E['Y'],Y) and np.array_equal(E['X'],X);keep=E['keep']
# Same held source native depth/semantic gate, no renderer output consulted.
_,gate,rows=sample('holdout');C={q['row']:q for q in json.load((P/'west-no14-heritage-holdout-cameras-private.json').open())}
report=[]
for row,g in zip(rows,gate):
 if row not in (85,92):continue
 c=C[row];O=B@np.array(c['cameraLocalM']);v=(points-O)@np.array(c['nativeFrame']).T;pix=(np.array(c['principal'])+c['focal']*v[:,:2]/v[:,2:])*.6;ix=np.floor(pix[:,0]).astype(int);iy=np.floor(pix[:,1]).astype(int)
 mask=np.zeros((600,840),bool);m=keep&g&(ix>=0)&(ix<840)&(iy>=0)&(iy<600);mask[iy[m],ix[m]]=True
 # Conservative exact native source support; no dilation into possible sky.
 y,x=np.where(mask);roi=np.zeros_like(mask);roi[max(0,y.min()-20):min(600,y.max()+21),max(0,x.min()-20):min(840,x.max()+21)]=True
 outside=~binary_dilation(roi,iterations=12)
 for name,a in [('supported',mask),('context',roi),('unrelated',outside)]:Image.fromarray(np.uint8(a*255)).save(P/f'no14-q{row}-{name}-roi-private.png')
 report.append(dict(row=row,supportedPixels=int(mask.sum()),contextPixels=int(roi.sum()),unrelatedPixels=int(outside.sum()),limits='Frozen native exact source strict projected pixels, prior actual renderer not yet loaded. No source sky/trees selected.'))
(P/'no14-actual-roi-frozen-private.json').write_text(json.dumps(dict(rows=report,gates={'perViewMaxRelativeMAE':1.03,'pairedMaxRelativeMAE':.90,'contextMaxRelativeMAE':1.03,'unrelatedMeanPairChangeMax':.001,'maxChangedAbove08OutsideContext':30}),indent=2));print(report)
