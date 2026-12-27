"""Compare fixed reserve photo plaza region; diagnostic texture error only.
Reserve region defined on source, not a rendered candidate."""
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
# independent source-only polygons; 330x220 preview coordinates.
marks=json.load(open(O/'lower-plaza-reserve-evaluation-marks-private.json'));polys={int(k):v for k,v in marks['polys'].items()};exclusions={int(k):v for k,v in marks['exclusions'].items()}
out=[]
for i in [64,66]:
 box=[390,320,900,600] if i==64 else [440,340,900,600]
 ref=Image.open(O/f'hotel-reserve{i}-raw-projected-private.png').convert('RGB').resize((900,600),Image.Resampling.LANCZOS).crop(box);src=np.asarray(ref,dtype=float)/255;w,h=ref.size;s=np.array([900/330,600/220]);m=Image.new('L',(w,h));d=ImageDraw.Draw(m);d.polygon([tuple(np.array(p)*s-np.array(box[:2]))for p in polys[i]],fill=255)
 for x,y,X,Y in exclusions[i]:d.rectangle(tuple(np.array([x,y])*s-np.array(box[:2]))+tuple(np.array([X,Y])*s-np.array(box[:2])),fill=0)
 mask=np.asarray(m)>0
 # Fixed source-neutral mask reduces residual pedestrians and colorful fixtures.
 neutral=mask & ((src.max(2)-src.min(2))<.19)&(src.mean(2)>.17)&(src.mean(2)<.87)
 g=cv2.cvtColor((src*255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
 # High-pass error records actual texture detail, not overall exposure alone.
 detail=g-cv2.GaussianBlur(g,(0,0),1.5)
 row={'wholePhotoReserve':i,'sourcePlazaPixels':int(mask.sum()),'sourceNeutralPixels':int(neutral.sum()),'variants':{}}
 for v in ['prior','actual','alternate','pbr','scan','hybrid','soft','activity','curbextension','curbtaper','curbplanters','curbtexture','curbflower','busflower','curbgrade','curbselected','selected']:
  p=O/f'lower-plaza-reserve{i}-{v}-private.png'
  if not p.exists():continue
  im=np.asarray(Image.open(p).convert('RGB').resize((w,h),Image.Resampling.LANCZOS),dtype=float)/255;err=np.abs(im-src).mean(2);l=cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)/255;hp=l-cv2.GaussianBlur(l,(0,0),1.5)
  row['variants'][v]={'wholeCropMAE':float(err.mean()),'plazaMAE':float(err[mask].mean()),'neutralPlazaMAE':float(err[neutral].mean()),'neutralDetailMAE':float(np.abs(hp-detail)[neutral].mean())}
 out.append(row)
(O/'lower-plaza-evaluation-public.json').write_text(json.dumps({'limits':'Fixed source-only lower plaza polygons and neutral color subset; independently withheld whole photo. Pixel scores are diagnostic, visual and translated view assessment required.','views':out},indent=2));print(json.dumps(out,indent=2))
