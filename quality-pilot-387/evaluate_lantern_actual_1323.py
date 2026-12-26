"""Exact same physical camera tile comparisons, actual native untouched
source colors evaluate fixed head and pier regions. Small crop dimensions
can have one-pixel Blender border rounding, explicitly verified."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320');d=p/'actual-1323';r=p/'actual-refs-1323';rows=[];out=Image.new('RGB',(1400,1000),'#222');dr=ImageDraw.Draw(out)
for i,q in enumerate(json.load(open(r/'refs-private.json'))):
 k=q['case'];fs=[r/q['reference']]+[d/(k+'-'+v+'-oidn.png') for v in ['base','anchored','lowered']]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];W,H=ims[0].size
 if any(abs(im.width-W)>1 or abs(im.height-H)>1 for im in ims):raise ValueError(('render border mismatch',[(f.name,im.size) for f,im in zip(fs,ims)]))
 A=[np.asarray(im.crop((0,0,min(x.width for x in ims),min(x.height for x in ims))),'f4')/255 for im in ims];h,w=A[0].shape[:2];row={'case':k,'nativeShape':list(ims[0].size),'regions':{}}
 for n in ['head','pier']:
  M=np.asarray(Image.open(r/(k+'-'+n+'-mask.png')))[:h,:w]>0;z=[float(abs(a[M]-A[0][M]).mean()) for a in A[1:]];row['regions'][n]={'pixels':int(M.sum()),'MAE':dict(zip(['base','anchored','lowered'],z))}
 for j,im in enumerate(ims):
  im.thumbnail((340,400));out.paste(im,(j*350,i*420));dr.text((j*350+3,i*420+400),k+' '+['native source','base','anchored','lowered'][j],fill='white')
 rows.append(row);print(row,flush=True)
out.save(d/'comparison-1323-private.jpg',quality=94);(d/'evaluation-1323-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual registered source camera tile, untouched source appearance; center geometry included in prior registration. Same fixed native masks, no source color fitted to holdout. Walking-eye visual check separate.'},indent=2))
