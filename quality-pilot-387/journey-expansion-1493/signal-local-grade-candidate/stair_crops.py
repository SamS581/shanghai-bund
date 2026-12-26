from crop_context import *
import crop_context as cc
cc.F=720
target=[191.5,-4.1,518.0]
ids=list(range(51,65))
for i in ids:
 im=crop(C[i],R[i],cam[i]['id'],target);im.save(O/f'stair-view-{i}-private.jpg',quality=94);d=ImageDraw.Draw(im)
 for x in range(0,W,50):d.line((x,0,x,H-1),fill=(38,70,50));d.text((x+2,5),str(x),fill='white')
 for y in range(0,H,50):d.line((0,y,W-1,y),fill=(38,70,50));d.text((2,y+5),str(y),fill='white')
 d.text((W//2,20),f'Capture {i}',fill='white');im.save(O/f'stair-overlay-{i}-private.jpg',quality=92)
