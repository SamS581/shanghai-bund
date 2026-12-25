"""Remove obvious foreground lamps/glow from the actual active six 463
training source RGBA images, preserving all retained RGB exactly. Manual
source-only masks, no reserve photos used. Do not remove the whole projection
layer (independent actual test was worse)."""
import numpy as np,json,cv2
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path(__file__).resolve().parent/'north-context-1016'/'active-projector-1090';d=p/'lamp-clean-1094';d.mkdir(exist_ok=True)
# cx,cy,rx,ry at native 1536×1536, read from six actual packed source images.
# Only unmistakable near lamp globes / poles / glow; no tower-lit windows.
marks={0:[(943,799,29,19),(994,796,30,29),(1040,805,22,18),(1139,792,39,42)],1:[(728,804,16,15),(774,801,16,18),(843,802,19,20),(959,800,24,36)],2:[(578,801,18,16),(633,799,20,20),(725,800,24,30),(1052,809,31,45)],3:[(603,804,21,17),(658,800,28,29),(696,804,18,20),(772,790,39,44)],4:[(358,807,18,16),(416,804,19,18),(489,806,19,25),(607,800,22,33),(1050,763,58,56)],5:[(157,801,15,18),(219,799,18,19),(291,800,19,24),(342,800,26,32),(691,800,36,46)]}
rows=[];proof=Image.new('RGB',(2*768,6*210),'#222');D=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
for i in range(6):
 im=np.asarray(Image.open(p/f'north-city-{i}.png-private.bin').convert('RGBA'));m=np.zeros(im.shape[:2],np.uint8)
 for x,y,rx,ry in marks[i]:cv2.ellipse(m,(x,y),(rx,ry),0,0,360,255,-1)
 mask=cv2.GaussianBlur(m.astype('f4')/255.,(0,0),2.2);A=im.copy();A[...,3]=np.uint8(im[...,3]*(1-mask));assert np.array_equal(A[...,:3],im[...,:3]);Image.fromarray(A,'RGBA').save(d/f'north-city-{i}-1094-rgba-private.png',compress_level=6);valid=im[...,3]>0;count=int((valid&(A[...,3]<im[...,3])).sum());rows.append({'sourceIndex':i,'explicitLampMasks':len(marks[i]),'originalAlphaPixels':int(valid.sum()),'affectedAlphaPixels':count,'affectedFraction':count/max(1,int(valid.sum()))})
 for j,arr in enumerate([im,A]):
  crop=Image.fromarray(arr,'RGBA').crop((0,550,1536,900)).resize((768,175));B=Image.new('RGBA',crop.size,(35,35,35,255));B.alpha_composite(crop);proof.paste(B.convert('RGB'),(j*768,i*210));D.text((j*768+4,i*210+180),f'source {i} | '+['original','lamp mask only'][j],font=font,fill='white')
proof.save(d/'proof-1094-private.jpg',quality=94);(d/'report-1094-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual source-atlas manual foreground lamp alpha exclusion; preserves original retained RGB byte-for-byte, does not fix misregistered geometry. Actual holdout evaluation pending.'},indent=2));print(rows,flush=True)
