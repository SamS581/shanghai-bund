import crop_context as cc
from PIL import Image,ImageDraw
import json,numpy as np,cv2
cc.F=1100;cv2.setNumThreads(1)
p=json.load(open(cc.O/'initial-roots-private.json'))
CAMS={'B':[61,62,64,65,66,68,69], 'C':[60,62,63,64,65,66,68], 'D':[57,59,60,61,62,63,65,68], 'E':[55,57,59,60,61,62,63,65], 'F':[54,55,57,59,60,61,62,63,65]}
targets={}
for k,ids in CAMS.items():
 q=np.array(p[k+'-front']);tar=q.copy();tar[1]=-2.4;targets[k]=tar.tolist();m=Image.new('RGB',(540*4,540*((len(ids)+3)//4)))
 for j,i in enumerate(ids):
  im=cc.crop(cc.C[i],cc.R[i],cc.cam[i]['id'],tar);im.save(cc.O/f'{k}-{i}-source-private.jpg',quality=93)
  dr=ImageDraw.Draw(im)
  for x in range(0,1080,25):dr.line((x,0,x,720),fill=(75,100,80));dr.text((x,5),str(x),fill='white')
  for y in range(0,720,25):dr.line((0,y,1080,y),fill=(75,100,80));dr.text((5,y),str(y),fill='white')
  for y in [q[1],-4.1,-2,0,1,2]:
   z=q.copy();z[1]=y;x,yy=cc.project(cc.C[i],z,tar);dr.ellipse((x-4,yy-4,x+4,yy+4),outline='red',width=2);dr.text((x+6,yy),str(round(y,2)),fill='yellow')
  im.save(cc.O/f'{k}-{i}-grid-private.jpg',quality=92)
  # central 600x600 crops, grid repeated labels for exact coords
  raw=Image.open(cc.O/f'{k}-{i}-source-private.jpg').crop((265,40,815,590)).resize((540,540));d=ImageDraw.Draw(raw)
  for x in range(275,815,25):xx=(x-265)*540/550;d.line((xx,0,xx,540),fill=(80,95,80));d.text((xx,4),str(x),fill='white')
  for y in range(50,590,25):yy=(y-40)*540/550;d.line((0,yy,540,yy),fill=(80,95,80));d.text((2,yy),str(y),fill='white')
  d.text((250,16),f'{k} camera {i}',fill='yellow');m.paste(raw,((j%4)*540,(j//4)*540))
 m.save(cc.O/f'{k}-contact-private.jpg',quality=92)
(cc.O/'target-cameras-private.json').write_text(json.dumps({'targets':targets,'indices':CAMS,'F':1100},indent=2))
