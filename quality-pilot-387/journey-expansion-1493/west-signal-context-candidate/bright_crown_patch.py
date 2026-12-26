from pathlib import Path
import numpy as np,json
from PIL import Image
O=Path(__file__).resolve().parent
q=np.load(O/'bright-geometry-v1-private.npz');r=json.load(open(O/'bright-geometry-v1-public.json'));v=q['V'][q['F']];mm=q['M'].copy()
ii=np.where((mm==9)&(abs(v[...,1].min(1)-100.4)<.01)&(abs(v[...,1].max(1)-119)<.01))[0]
assert len(ii)==8
# Native texture only on front broad glass box. The sparsely supported tier colors are not selected.
row=next(x for x in json.load(open(O/'bright-crown-v2-public.json'))['rows']if x['part']=='glass'and x['edge']==0)
mt=dict(name='Bright crown upper glass source-supported dusk (2026)',rgb=r['materials'][9]['rgb'],roughness=.56,observedAtlas=row['atlas'],fallbackMaterialIndex=9,atlasAlphaMeaning='Static supported appearance; alpha zero uses opaque fallback')
mm[ii[:2]]=len(r['materials']);r['materials'].append(mt);r['buildVersion']=2;r['additionalObservedCrownGlass']=row;r['limits']+=' Optional v2 upper-front glass includes native source-derived signage and panel color. Crown tier texture candidates rejected for sparse support.'
np.savez_compressed(O/'bright-geometry-v2-private.npz',V=q['V'],F=q['F'],M=mm,UV=q['UV'])
(O/'bright-geometry-v2-public.json').write_text(json.dumps(r,indent=2))
print(row)
