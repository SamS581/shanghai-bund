"""Fixed metric south façade texture, calibrated using training-only geometry.
Mask occluding red building, trees, road and sky, select a native medoid."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
d=Path('quality-pilot-387/hsbc-south-flank-903')
r=json.load(open(d/'plane-904-public.json'));M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
C=np.array(r['sidePlaneCenterXZ']);T=np.array(r['alongAxisXZ']);N=np.array(r['southNormalXZ'])
front=json.load(open('quality-pilot-387/hsbc-front-646/portico-fit-647-private.json'));ang=np.deg2rad(front['eastNormalAngleDeg']);E=np.array([np.cos(ang),np.sin(ang)]);P0=np.linalg.solve(np.stack([E,N]),[np.array(front['centerXZ'])@E,C@N])
hi=float((P0-C)@T);lo=-34.0;bottom=-2.25;top=26.4;W,H=1536,1024
uu,vv=np.meshgrid(np.linspace(lo,hi,W,dtype='f4'),np.linspace(top,bottom,H,dtype='f4'));XZ=C+uu[...,None]*T;P=np.stack([XZ[...,0],vv,XZ[...,1]],-1).astype('f4')
# Includes actual westward silhouette, excluding upper background towers.
polys={244:[(408,315),(610,205),(610,699),(421,678),(411,611),(402,566),(403,441)],256:[(372,335),(631,218),(631,686),(477,675),(446,625),(436,596),(436,446),(374,435)],268:[(314,345),(660,236),(660,642),(533,643),(532,570),(522,475),(481,459),(438,414),(314,413)],280:[(265,355),(691,238),(691,651),(567,647),(563,574),(556,497),(526,468),(390,414),(265,411)],292:[(220,371),(690,260),(690,630),(595,631),(575,572),(574,491),(541,460),(367,414),(220,414)]}
keys=[280,292,268,256,244];colors=[];masks=[]
for k in keys:
 q=M[k];po=poses[q['sourceId']];ray=P-np.array(po['cameraLocalM'],'f4');dist=np.linalg.norm(ray,axis=-1);loc=ray@np.array(po['rotationCameraToWorld'],'f4');lon=np.mod(np.arctan2(loc[...,0],-loc[...,2])/(2*np.pi),1);lat=.5-np.arcsin(np.clip(loc[...,1]/dist,-1,1))/np.pi
 im=np.array(Image.open(Path('native-route-train')/(q['sourceId']+'.jpg')).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 labels=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));sem=labels[np.clip((lat*labels.shape[0]).astype(int),0,labels.shape[0]-1),(lon*labels.shape[1]).astype(int)%labels.shape[1]]
 v=(P-np.array(q['cameraWorldM'],'f4'))@np.array(q['rotationWorldToCamera'],'f4').T;uv=v[...,:2]/v[...,2:3]*q['focalPx']+np.array(q['imageSize'],'f4')/2
 mask=np.zeros((864,1152),'u1');cv2.fillPoly(mask,[np.array(polys[k],'i4')],1);mask=cv2.erode(mask,np.ones((7,7),'u1'));support=cv2.remap(mask,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
 ok=support&np.isin(sem,[2,6,7]);ok=cv2.erode(ok.astype('u1'),np.ones((3,3),'u1'))>0
 colors.append(rgb);masks.append(ok)
A=np.stack(colors);V=np.stack(masks);n=V.sum(0);out=np.zeros((H,W,3),'u1')
for y in range(0,H,96):
 sl=slice(y,min(y+96,H));a=A[:,sl].astype('f4');ok=V[:,sl];score=np.zeros(ok.shape,'f4')
 for i in range(len(keys)):
  for j in range(len(keys)):
   if i!=j:score[i]+=np.minimum(np.abs(a[i]-a[j]).mean(-1),75)*ok[j]
  score[i]/=np.maximum(ok.sum(0)-1,1);score[i]+=i*.6;score[i,~ok[i]]=1e5
 idx=score.argmin(0);out[sl]=np.take_along_axis(a,idx[None,...,None],axis=0)[0].astype('u1')
valid=n>=2
rgba=np.dstack([out,valid.astype('u1')*255]);Image.fromarray(rgba).save(d/'dusk-side-905-rgba.png')
rep={'centerXZ':C.tolist(),'alongAxisXZ':T.tolist(),'normalXZ':N.tolist(),'frontCornerXZ':P0.tolist(),'alongRangeM':[lo,hi],'heightRangeM':[bottom,top],'sourceStations':keys,'corroboratedCoverage':float(valid.mean()),'oneViewCoverage':float((n>0).mean()),'strongThreeViewCoverage':float((n>=3).mean()),'limits':'Observed south side only, heavily occluded lower and rear wall. Unobserved pixels remain transparent. Metric plane from training fit; whole-photo holdouts reserved.'}
(d/'atlas-905-public.json').write_text(json.dumps(rep,indent=2));print(rep)
im=Image.fromarray(rgba);im.thumbnail((1000,750));canvas=Image.new('RGB',im.size,'#333333');canvas.paste(im,(0,0),im.getchannel('A'));canvas.save(d/'atlas-905-proof-private.jpg',quality=94)
