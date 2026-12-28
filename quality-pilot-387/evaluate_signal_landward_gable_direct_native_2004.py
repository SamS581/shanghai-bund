"""Fixed source neutral heritage facade mask in independent source cameras;
actual physical prior and source-textured facade renders use identical scene
and camera. Avoid source vegetation, shadows and other moving content."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image,ImageDraw,ImageFont
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');boxes={52:(75,30,350,220),53:(90,30,365,220),57:(185,30,455,220)};polys={52:[(93,62),(155,36),(227,35),(287,51),(310,77),(311,186),(95,186)],53:[(107,65),(170,37),(240,36),(300,52),(323,84),(324,190),(110,190)],57:[(212,67),(271,37),(344,37),(391,57),(422,87),(423,194),(211,195)]};out=[];panel=Image.new('RGB',(825,660),'#20242b');dd=ImageDraw.Draw(panel);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for j,i in enumerate((52,53,57)):
 box=boxes[i];p=R/(f'northern-upper-deck-local-eval{i}-private.jpg'if i==57 else f'northern-lawn-landward-reserve{i}-private.jpg');src=Image.open(p).convert('RGB').resize((750,562),Image.Resampling.LANCZOS).crop(box);a=np.asarray(src,dtype=np.float32)/255;w,h=src.size;mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.int32(np.asarray(polys[i])-np.array(box[:2]))],1);r,g,b=a.transpose(2,0,1);l=a@np.array([.2126,.7152,.0722]);neutral=(mask>0)&(np.ptp(a,axis=2)<.18)&(l>.24)&(l<.88)&~((g>r*.93)&(g>b*1.08)&(l<.45));neutral=cv2.morphologyEx(neutral.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0;row={'view':j+1,'fixedSourceNeutralFacadePixels':int(neutral.sum())};ims=[src]
 for tag in ('gableprior','gabletexture'):
  f=R/f'mature-landward-canopy-reserve{i}-{tag}-private.png'
  if not f.exists():continue
  im=Image.open(f).convert('RGB');im=im.resize((w,h),Image.Resampling.LANCZOS)if im.size!=(w,h)else im;x=np.asarray(im,dtype=np.float32)/255;row[tag]={'fixedNeutralFacadeRGBError':float(abs(x[neutral]-a[neutral]).mean()),'wholeCropRGBError':float(abs(x-a).mean())};ims.append(im)
 if 'gabletexture'in row:row['fixedFacadeErrorReductionPercent']=100*(1-row['gabletexture']['fixedNeutralFacadeRGBError']/row['gableprior']['fixedNeutralFacadeRGBError'])
 out.append(row)
 for k,im in enumerate(ims):panel.paste(im,(k*275,j*220+25));dd.text((k*275+6,j*220+4),('Actual reserve','Prior facade','Direct source material')[k],font=font,fill='white')
rep={'views':out,'limits':'Approximate independently reserved neutral heritage facade region; projection, source-time illumination and foliage occlusion uncertain. Actual physical matched renders, not a claim of complete recreation.'};print(rep,flush=True);(R/'landward-gable-direct-native-evaluation-public.json').write_text(json.dumps(rep,indent=2));panel.save(R/'cp1026-facade-direct-native-proof-private.jpg',quality=94)
