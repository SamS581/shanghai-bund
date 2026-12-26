from crop_context import *
import crop_context as cc
cc.F=720
target=[191.5,-4.1,518.]
d=json.load(open(P/'signal-tower-landward-stair-prototype-1571/stair-anchors-aggregate-public.json'))['anchors']
for i in [53,55,56,57,58,59,60,61,62,63,64]:
 im=Image.open(O/f'stair-view-{i}-private.jpg');dd=ImageDraw.Draw(im)
 for j,(k,row) in enumerate(d.items()):
  p=project(C[i],np.array(row['worldXYZ']),target);x,y=p
  if -100<x<W+100 and -100<y<H+100:
   dd.ellipse((x-4,y-4,x+4,y+4),outline=['lime','cyan','orange','pink','red','yellow'][j],width=3);dd.text((x+5,y+3),k[:24],fill='white')
 im.save(O/f'stair-prior-overlay-{i}-private.jpg',quality=93)
