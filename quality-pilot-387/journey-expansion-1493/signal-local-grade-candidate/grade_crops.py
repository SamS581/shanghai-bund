from pathlib import Path
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;src=O.parent/'signal-lower-planter-candidate'
# actual perspectives produced previously, crop grade target details.
box={64:(75,455,420,215),65:(130,450,450,225),66:(270,460,330,240),68:(440,455,310,155),69:(470,440,280,130),70:(490,405,220,110)}
for i,(x0,y0,w,h) in box.items():
 im=Image.open(src/f'bench-view-{i}-private.jpg').crop((x0,y0,x0+w,y0+h)).resize((w*2,h*2));d=ImageDraw.Draw(im)
 for x in range((10-x0%10)%10,w,10):d.line((x*2,0,x*2,h*2),fill=(38,78,50));d.text((x*2+1,5),str(x0+x),fill='white')
 for y in range((10-y0%10)%10,h,10):d.line((0,y*2,w*2,y*2),fill=(38,78,50));d.text((1,y*2+5),str(y0+y),fill='white')
 d.text((w*2-30,10),str(i),fill='yellow');im.save(O/f'grade-detail-{i}-private.jpg',quality=95)
