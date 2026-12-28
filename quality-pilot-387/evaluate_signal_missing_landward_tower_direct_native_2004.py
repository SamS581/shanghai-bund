"""Compare actual before/after physical tower crops with three separately
reserved source upper silhouettes. Fixed approximate source polygon excludes
foreground occluders; RGB error and visual fidelity are judged separately."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.loads((R/'missing-landward-tower-holdout-marks-private.json').read_text());polys={52:[[130,32],[218,18],[242,25],[258,60],[279,69],[278,190],[107,190],[106,74],[130,69]],53:[[129,29],[221,17],[245,25],[259,58],[275,68],[275,190],[103,190],[103,74],[129,68]],57:[[129,29],[223,15],[247,24],[258,54],[275,66],[273,225],[104,225],[104,72],[129,68]]};rows=[];canvas=Image.new('RGB',(870,900),'#20242b');dd=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
for j,i in enumerate((52,53,57)):
 f=R/f'missing-landward-tower-render{i}-crop-private.json'
 if not f.exists():continue
 crop=json.loads(f.read_text())['crop'];x0,y0,x1,y1=crop;srcf=R/(f'northern-upper-deck-local-eval{i}-private.jpg'if i==57 else f'northern-lawn-landward-reserve{i}-private.jpg');src=Image.open(srcf).convert('RGB').resize((750,562),Image.Resampling.LANCZOS).crop(crop);a=np.asarray(src,dtype=np.float32)/255;w,h=src.size;xy=(np.asarray(polys[i])/2+np.array(D[str(i)]['crop'][:2]))*[.5,562/1125]-[x0,y0];mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.rint(xy).astype(np.int32)],1);mask=cv2.erode(mask,np.ones((3,3),np.uint8))>0;row={'view':j+1,'fixedUpperTowerPixels':int(mask.sum())};assert mask.sum()>200;ims=[src]
 for tag in ('candidate','directnative'):
  f=R/f'missing-landward-tower-render{i}-{tag}-private.png'
  if not f.exists():continue
  img=Image.open(f).convert('RGB');img=img.resize((w,h),Image.Resampling.BILINEAR)if img.size!=(w,h)else img;x=np.asarray(img,dtype=np.float32)/255;row[tag]={'fixedTowerRGBError':float(abs(x[mask]-a[mask]).mean()),'wholeCropRGBError':float(abs(x-a).mean())};ims.append(img)
 if 'directnative' in row:row['fixedTowerErrorReductionPercent']=100*(1-row['directnative']['fixedTowerRGBError']/row['candidate']['fixedTowerRGBError'])
 rows.append(row)
 for k,p in enumerate(ims):
  # 2× display magnification only; do not synthesize image details.
  v=p.resize((p.width*2,p.height*2),Image.Resampling.NEAREST);cx=k*290+max(0,(290-v.width)//2);canvas.paste(v,(cx,j*300+27));dd.text((k*290+8,j*300+6),['Actual source','Perspective-based texture','Direct original panorama'][k],font=font,fill='white')
rep={'views':rows,'limits':'Actual matched calibrated physical-render crops and three separate source photographs. Fixed approximate silhouette mask chosen in source image independently from rendered candidate. Source resolution/display differs; 2× nearest display magnification only.'};print(rep,flush=True);(R/'missing-landward-tower-direct-native-eval-public.json').write_text(json.dumps(rep,indent=2));canvas.save(R/'cp1022-tower-direct-native-proof-private.jpg',quality=96)
