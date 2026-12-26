from crop_context import *
import crop_context as cc
cc.F=1100;target=[176.0,-5.1,518.2]
for i in range(55,66):
 im=crop(C[i],R[i],cam[i]['id'],target);im.save(O/f'planter-view-{i}-private.jpg',quality=95);d=ImageDraw.Draw(im)
 for x in range(0,W,50):d.line((x,0,x,H-1),fill=(38,70,50));d.text((x+2,5),str(x),fill='white')
 for y in range(0,H,50):d.line((0,y,W-1,y),fill=(38,70,50));d.text((2,y+5),str(y),fill='white')
 d.text((W//2,20),f'Capture {i}',fill='white');im.save(O/f'planter-overlay-{i}-private.jpg',quality=93)
