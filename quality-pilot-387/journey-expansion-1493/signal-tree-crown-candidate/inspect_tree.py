import crop_context as cc
from PIL import Image,ImageDraw
import json
cc.F=850
T=[191,-1.5,547.8]
ii=[58,60,62,64,65,66,68,69,70,71,72]
mont=Image.new('RGB',(1080*3,720*4))
for j,i in enumerate(ii):
 im=cc.crop(cc.C[i],cc.R[i],cc.cam[i]['id'],T)
 im.save(cc.O/f'crown-source-{i}-private.jpg')
 d=ImageDraw.Draw(im)
 for x in range(0,1080,50):d.line((x,0,x,720),fill=(90,110,90)); d.text((x,10),str(x),fill='white')
 for y in range(0,720,50):d.line((0,y,1080,y),fill=(90,110,90));d.text((10,y),str(y),fill='white')
 d.text((500,20),str(i),fill='yellow')
 for y in [-6.293,-4.084,-2,0,2,4]:
  x,p=cc.project(cc.C[i],[191,y,547.85],T);d.ellipse((x-5,p-5,x+5,p+5),outline='red',width=2);d.text((x+7,p),str(y),fill='yellow')
 im.save(cc.O/f'crown-grid-{i}-private.jpg')
 mont.paste(im,((j%3)*1080,(j//3)*720))
mont.resize((1620,1440)).save(cc.O/'contact-private.jpg')
