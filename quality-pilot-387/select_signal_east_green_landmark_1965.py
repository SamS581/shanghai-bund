"""Freeze the consistently improved green-high upper facade subset before
reading any of four new complete-photo reserves. Keep all other city geometry.
Use exactly the direct training fit and multi-angle UV material already tested.
"""
import json,cv2,numpy as np
from pathlib import Path
O=Path('journey-expansion-1493/signal-east-multiview-1958')
d=np.load(O/'east-direct-landmark53-private.npz');p=json.load(open(O/'east-direct-landmark-planes-public.json'))['landmarks'];off=0
for q in p:
 if not q['selectedForTrial']:continue
 n=q['vertices']
 if q['landmark']=='green-high':break
 off+=n
else:raise RuntimeError('selected object missing')
tri=d['triangles'];tri=tri[np.all((tri>=off)&(tri<off+n),axis=1)]-off
np.savez_compressed(O/'east-selected-green-high53-private.npz',position=d['position'][off:off+n],uv=d['uv'][off:off+n],triangles=tri)
im=cv2.imread(str(O/'east-direct-landmark-mask53-private.png'),cv2.IMREAD_UNCHANGED);m=np.zeros_like(im);m[363:432,584:653]=im[363:432,584:653]
cv2.imwrite(str(O/'east-selected-green-high-mask53-private.png'),m)
prior=json.load(open(O/'east-landmark-radiance-evaluation-public.json'))['rows'];rows=[]
for t in prior:
 a=next(v for v in t['variants']if v['variant']=='current')['landmarks']['green-high'];b=next(v for v in t['variants']if v['variant']=='radiance-angular')['landmarks']['green-high'];assert b<a;rows.append({'row':t['row'],'before':a,'after':b})
rep={'selectedLandmark':'green-high','vertices':n,'triangles':len(tri),'sourceRect':[584,363,653,432],'initialTestRows':rows,'newWholePhotoReserveRows':[52,64,70,82],'limits':'Subset fixed before inspecting new reserve photos. Previously tested angular texture, same fixed geometry and source53 mask. Production not selected until novel views and translated walking test.'}
(O/'east-selected-green-high-plan-public.json').write_text(json.dumps(rep,indent=2))
print(rep)
