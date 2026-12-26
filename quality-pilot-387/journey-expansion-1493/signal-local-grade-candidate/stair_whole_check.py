from crop_context import *
import crop_context as cc
cc.F=720;target=[191.5,-4.1,518.]
allpose=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));r=json.load(open(O/'stair-fixed-axis-fit-private.json'));p=r['parametersFixedGuardAxis'];s,y,run,rise,t=p;origin=np.array(json.load(open(P/'signal-tower-landward-stair-prototype-1571/report.json'))['frameOriginXYZ']);d=np.array([np.cos(t),0,np.sin(t)]);n=np.array([-np.sin(t),0,np.cos(t)])
def world(k,w):
 q=origin+d*(s+run*k)+n*w;q[1]=y-rise*k;return q
out={}
for i in [87,92,97,102]:
 o=allpose[i];assert o['role']=='appearance-reserve';c=np.array(o['candidateCameraLocalM']);rot=np.array(o['rotationCameraToWorld']);im=crop(c,rot,o['id'],target);im.save(O/f'stair-whole-{i}-private.jpg',quality=93)
 dr=ImageDraw.Draw(im);rows=[]
 for k in range(11):
  a,b=project(c,world(k,.20),target),project(c,world(k,3.0),target);dr.line([tuple(a),tuple(b)],fill='lime',width=1);dr.text(tuple(b),str(k),fill='yellow');rows.append([a.tolist(),b.tolist()])
 im.save(O/f'stair-whole-overlay-{i}-private.jpg',quality=93);out[i]=rows
(O/'stair-whole-projections-private.json').write_text(json.dumps(out,indent=2))
