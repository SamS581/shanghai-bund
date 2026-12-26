from PIL import Image,ImageDraw
import json
from pathlib import Path
O=Path(__file__).parent
for name in ['bright','kaishi']:
 data=json.load(open(O/f'{name}-whole-projections-private.json'));images=[]
 for i,row in data.items():
  first=list(row.values())[0]; w=130 if name=='bright' else 140;h=150 if name=='bright' else 100
  x0=max(0,int(first[0]-w/2));y0=max(0,int(first[1]-18))
  im=Image.open(O/f'{name}-whole-{i}-private.jpg').crop((x0,y0,x0+w,y0+h)).resize((w*3,h*3));dr=ImageDraw.Draw(im)
  for x in range((10-x0%10)%10,w,10):dr.line((x*3,0,x*3,h*3),fill=(35,70,58));dr.text((x*3+1,2),str(x0+x),fill='white')
  for y in range((10-y0%10)%10,h,10):dr.line((0,y*3,w*3,y*3),fill=(35,70,58));dr.text((0,y*3),str(y0+y),fill='white')
  dr.text((w*3-30,12),i,fill='white');images.append(im)
 out=Image.new('RGB',(w*9,h*6))
 for j,im in enumerate(images):out.paste(im,((j%3)*w*3,(j//3)*h*3))
 out.save(O/f'{name}-whole-detail-private.jpg',quality=95)
