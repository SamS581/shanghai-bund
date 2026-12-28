"""Frozen source-only lower-plaza masks and local detail error using current
same-camera actual renders; no training input from the reserve images."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.loads((R/'lower-plaza-reserve-evaluation-marks-private.json').read_text());out=[]
for i in (64,66):
 box=[390,320,900,600]if i==64 else[440,340,900,600];ref=Image.open(R/f'hotel-reserve{i}-raw-projected-private.png').convert('RGB').resize((900,600),Image.Resampling.LANCZOS).crop(box);src=np.asarray(ref,dtype=np.float32)/255;w,h=ref.size;s=np.array([900/330,600/220]);im=Image.new('L',(w,h));d=ImageDraw.Draw(im);d.polygon([tuple(np.array(p)*s-np.array(box[:2]))for p in D['polys'][str(i)]],fill=255)
 for x,y,X,Y in D['exclusions'][str(i)]:d.rectangle(tuple(np.array([x,y])*s-np.array(box[:2]))+tuple(np.array([X,Y])*s-np.array(box[:2])),fill=0)
 mask=np.asarray(im)>0;mask&=(src.max(2)-src.min(2)<.19)&(src.mean(2)>.17)&(src.mean(2)<.87)
 l=src@np.array([.2126,.7152,.0722]);hp=l-cv2.GaussianBlur(l,(0,0),1.5);row={'localSourceReserve':i,'pixels':int(mask.sum()),'sourceDetailMagnitude':float(abs(hp[mask]).mean())}
 for v in ('prior','pbrnative'):
  p=R/f'lower-plaza-reserve{i}-native-tiles-{v}-private.png'
  if not p.exists():continue
  a=np.asarray(Image.open(p).convert('RGB').resize((w,h),Image.Resampling.LANCZOS),dtype=np.float32)/255;al=a@np.array([.2126,.7152,.0722]);ahp=al-cv2.GaussianBlur(al,(0,0),1.5);row[v]={'fixedNeutralPlazaRGBError':float(abs(a[mask]-src[mask]).mean()),'fixedDetailError':float(abs(ahp[mask]-hp[mask]).mean()),'renderDetailMagnitude':float(abs(ahp[mask]).mean())}
 out.append(row)
print(json.dumps(out,indent=2));(R/'lower-plaza-native-pbr-evaluation-public.json').write_text(json.dumps({'limits':'Separate local source masks and matched physical renders, high-pass metric not proof of realism.','views':out},indent=2))
