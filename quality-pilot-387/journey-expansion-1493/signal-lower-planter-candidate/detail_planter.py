from PIL import Image, ImageDraw
from pathlib import Path
O=Path(__file__).parent
for i,(x0,y0) in {64:(580,310),65:(560,310),66:(540,310),68:(505,315),69:(510,310),70:(500,320),71:(500,330),72:(500,325)}.items():
 w,h=145,105;im=Image.open(O/f'bench-view-{i}-private.jpg').crop((x0,y0,x0+w,y0+h)).resize((w*4,h*4));d=ImageDraw.Draw(im)
 for x in range((10-x0%10)%10,w,10):d.line((x*4,0,x*4,h*4),fill=(38,80,60));d.text((x*4+1,5),str(x0+x),fill='white')
 for y in range((10-y0%10)%10,h,10):d.line((0,y*4,w*4,y*4),fill=(38,80,60));d.text((1,y*4+5),str(y0+y),fill='white')
 d.text((w*4-30,12),str(i),fill='yellow');im.save(O/f'bench-detail-{i}-private.jpg',quality=95)
