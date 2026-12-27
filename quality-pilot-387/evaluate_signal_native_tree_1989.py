"""Fixed independently marked source crown and surrounding regions."""
import numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
r=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
d=json.load(open(r/'native-tree-1989-render-public.json'));marks=json.load(open(r/'adjacent-roadside-crown-marks-private.json'))['reserves'];res=[]
for i in [64,66]:
 box=next(v['crop']for v in d['views']if v['wholePhotoReserve']==i)
 ref=Image.open(r/f'hotel-reserve{i}-raw-projected-private.png').convert('RGB').resize((900,600),Image.Resampling.LANCZOS).crop(box)
 w,h=ref.size;src=np.asarray(ref,dtype=float)/255
 m=Image.new('L',(w,h));ImageDraw.Draw(m).polygon([tuple(np.array(p)*2-np.array(box[:2]))for p in marks[str(i)]],fill=255);mask=np.asarray(m)>0
 rec={'wholePhotoReserve':i,'fixedCrownPixels':int(mask.sum()),'candidateComparison':{}}
 for v in ['prior','candidate','hybrid']:
  if not (r/f'native-tree-reserve{i}-{v}-private.png').exists():continue
  im=Image.open(r/f'native-tree-reserve{i}-{v}-private.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS);p=np.asarray(im,dtype=float)/255
  e=np.abs(p-src).mean(2);rec['candidateComparison'][v]={'wholeCropMAE':float(e.mean()),'crownMAE':float(e[mask].mean()),'outsideCrownMAE':float(e[~mask].mean())}
 res.append(rec)
out={'limits':'Fixed independently marked crown region; comparison is diagnostic and does not prove individual leaf geometry or species. Actual render assessment required.','views':res}
(r/'native-tree-1989-evaluation-public.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
