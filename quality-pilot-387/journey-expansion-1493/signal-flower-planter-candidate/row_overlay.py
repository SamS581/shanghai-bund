from crop_context import *
import crop_context as cc
cc.F=1100;target=[176.,-5.1,518.2];r=json.load(open(O/'planter-row-fit-private.json'));p=np.array(r['parameters'])
def loc(k):
 x,y,z,t,s,dy=p;return np.array([x+k*s*np.cos(t),y+k*dy,z+k*s*np.sin(t)])
for i in [57,58,59,60,61,62,63,64,65]:
 im=Image.open(O/f'planter-view-{i}-private.jpg');d=ImageDraw.Draw(im)
 for k in range(12):
  x,y=project(C[i],loc(k),target);d.ellipse((x-4,y-4,x+4,y+4),outline='lime'if k<5 else 'cyan',width=2);d.text((x+5,y-8),str(k),fill='white')
 im.save(O/f'planter-row-overlay-{i}-private.jpg',quality=94)
