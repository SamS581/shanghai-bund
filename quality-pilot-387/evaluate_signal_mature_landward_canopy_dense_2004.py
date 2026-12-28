"""Fixed source-only mature canopy assessment on three separate source
photographs. Compare actual physically rendered prior/fill and surrounding
neutral architecture. Metrics supplement, do not replace perceptual review."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');boxes={52:(75,30,350,220),53:(90,30,365,220),57:(185,30,455,220)};polys={52:[(90,88),(125,66),(265,64),(305,77),(310,150),(290,177),(190,170),(130,150),(90,148)],53:[(105,95),(137,75),(280,68),(320,83),(322,151),(305,178),(205,174),(145,159),(105,150)],57:[(213,93),(252,72),(384,69),(416,89),(425,147),(392,168),(300,170),(240,153),(210,146)]};canvas=Image.new('RGB',(825,660),'#20242b');d=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16);rows=[]
for j,i in enumerate((52,53,57)):
 box=boxes[i];f=R/(f'northern-upper-deck-local-eval{i}-private.jpg'if i==57 else f'northern-lawn-landward-reserve{i}-private.jpg');src=Image.open(f).convert('RGB').resize((750,562),Image.Resampling.LANCZOS).crop(box);a=np.asarray(src,dtype=np.float32)/255;w,h=src.size;P=np.asarray(polys[i])-np.array(box[:2]);region=np.zeros((h,w),np.uint8);cv2.fillPoly(region,[P.astype(np.int32)],1);region=region>0;r,g,b=a.transpose(2,0,1);l=a@np.array([.2126,.7152,.0722]);veg=region&(g>r*.91)&(g>b*1.04)&(l>.025)&(l<.39);veg=cv2.morphologyEx(veg.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0;neutral=(~region)&(a.max(2)-a.min(2)<.14)&(l>.19)&(l<.8);row={'view':j+1,'fixedSourceVegetationPixels':int(veg.sum()),'fixedNeutralSurroundingPixels':int(neutral.sum())};ims=[src]
 for tag in ('fill','dense'):
  p=R/f'mature-landward-canopy-reserve{i}-{tag}-private.png'
  if not p.exists():continue
  im=Image.open(p).convert('RGB');im=im.resize((w,h),Image.Resampling.LANCZOS)if im.size!=(w,h)else im;x=np.asarray(im,dtype=np.float32)/255;row[tag]={'sourceVegetationRGBError':float(abs(x[veg]-a[veg]).mean()),'neutralSurroundingRGBError':float(abs(x[neutral]-a[neutral]).mean()),'wholeCropRGBError':float(abs(x-a).mean())};ims.append(im)
 if 'dense' in row:row['fixedVegetationErrorReductionPercent']=100*(1-row['dense']['sourceVegetationRGBError']/row['fill']['sourceVegetationRGBError'])
 rows.append(row)
 for k,p in enumerate(ims):canvas.paste(p,(k*275,j*220+25));d.text((k*275+6,j*220+4),('Actual source','Sparse lower foliage','Denser lower foliage')[k],font=font,fill='white')
rep={'views':rows,'limits':'Three local source photos excluded from new foliage fit, approximate source dark foliage mask and surrounding neutral materials. Scene still approximate, color and silhouette only, no claim of exact branches.'};print(rep,flush=True);(R/'mature-landward-lower-canopy-dense-evaluation-public.json').write_text(json.dumps(rep,indent=2));canvas.save(R/'cp1027-mature-dense-canopy-proof-private.jpg',quality=94)
