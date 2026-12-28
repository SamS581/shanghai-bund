"""Validate actual integrated material/tower render against the separately
verified source 57 camera. Fixed local pavement and tower regions; full frame
includes unmodeled dynamic people and context, not a photorealism proof."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');i=57;src=Image.open(R/f'northern-upper-deck-local-eval{i}-private.jpg').convert('RGB').resize((750,562),Image.Resampling.LANCZOS);a=np.asarray(src,dtype=np.float32)/255;mask=np.asarray(Image.open(R/'northern-upper-deck-local-eval57-fixed-mask-private.png').convert('L'))>0;D=json.loads((R/'missing-landward-tower-holdout-marks-private.json').read_text())['57'];poly=np.array([[129,29],[223,15],[247,24],[258,54],[275,66],[273,225],[104,225],[104,72],[129,68]])/2+np.array(D['crop'][:2]);poly*=np.array([.5,562/1125]);tm=np.zeros((562,750),np.uint8);cv2.fillPoly(tm,[np.rint(poly).astype(np.int32)],1);tm=cv2.erode(tm,np.ones((3,3),np.uint8))>0;report={};images=[]
for tag,f in [('prior','northern-upper-deck-local-eval57-cp1015prior-render-private.png'),('stoneOnly','northern-upper-deck-local-eval57-cp1015detail-render-private.png'),('towerOnly','missing-landward-tower-render57-candidate-full-private.png'),('integrated','northern-upper-deck-local-eval57-cp1020integrated-render-private.png')]:
 p=R/f
 if not p.exists():continue
 im=Image.open(p).convert('RGB');x=np.asarray(im,dtype=np.float32)/255;assert x.shape==a.shape;report[tag]={'wholeFrameRGBError':float(abs(x-a).mean()),'fixedPavementRGBError':float(abs(x[mask]-a[mask]).mean()),'fixedTowerRGBError':float(abs(x[tm]-a[tm]).mean())};images.append((tag,im))
rep={'fixedPavementPixels':int(mask.sum()),'fixedTowerPixels':int(tm.sum()),'views':report,'limits':'Actual integrated physical render and previously frozen local source masks; separate source photo not used for tower or new pavement fit. Dynamic people and other scene limitations remain.'};print(rep);(R/'integrated-tower-stone-eval-public.json').write_text(json.dumps(rep,indent=2));canvas=Image.new('RGB',(1500,404),'#20242b');draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18);ims=[('Actual reserved source',src)]+[(x,p)for x,p in images if x in ('prior','integrated')]
for j,(lab,im) in enumerate(ims):canvas.paste(im.resize((500,374),Image.Resampling.LANCZOS),(500*j,30));draw.text((500*j+9,6),lab,font=font,fill='white')
canvas.save(R/'cp1020-integrated-dusk-proof-private.jpg',quality=94)
