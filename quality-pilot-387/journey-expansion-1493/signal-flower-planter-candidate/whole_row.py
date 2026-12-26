from crop_context import *
import crop_context as cc
cc.F=1100;target=[176.,-5.1,518.2]
r=json.load(open(O/'planter-row-fit-private.json'));q=np.array(r['flowerCenterXYZ']);extra=json.load(open(O/'planter-extra-centers-private.json'))['rows'];q=np.vstack([q]+[np.array(extra[str(i)]['xyz'])[None,:]for i in [5,6,7]])
p0=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));ids=[87,92,97,102,107]
out={}
for i in ids:
 p=p0[i];assert p['role']=='appearance-reserve';c=np.array(p['candidateCameraLocalM']);rot=np.array(p['rotationCameraToWorld']);im=crop(c,rot,p['id'],target);im.save(O/f'planter-whole-{i}-private.jpg',quality=94);d=ImageDraw.Draw(im);rows=[]
 for k,v in enumerate(q):
  x,y=project(c,v,target);d.ellipse((x-5,y-5,x+5,y+5),outline='lime',width=2);d.text((x+6,y-8),str(k),fill='white');rows.append([float(x),float(y)])
 im.save(O/f'planter-whole-overlay-{i}-private.jpg',quality=95);out[i]=rows
(O/'planter-whole-projection-private.json').write_text(json.dumps(out,indent=2))
