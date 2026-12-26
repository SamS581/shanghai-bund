"""Predeclared whole-panorama appearance reserves in source-supported
tree regions, actual native rectilinear source crop and semantic masks.
Geometry-only station/heading selection; no reserve image fitted."""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');o=p/'route-native-canopy-1410/holdout-1415';o.mkdir(exist_ok=True);Q=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];W,H=768,576;f=W/(2*np.tan(np.deg2rad(82/2)));Y,X=np.mgrid[:H,:W];cv2.setNumThreads(1);rows=[];used=set();proof=Image.new('RGB',(3*512,2*410),'#222');g=ImageDraw.Draw(proof)
# Regions with independently corroborated 1410 volume. Heading specified
# before looking at source appearance: west, north-west, west, north-west.
for j,(station,head) in enumerate([(-66,180.),(8,205.),(78,180.),(112,230.),(278,180.)]):
 q=min((q for q in Q if q['id'] not in used),key=lambda q:abs(q['cameraLocalM'][2]-station));used.add(q['id']);theta=math.radians(head);fw=np.array([math.cos(theta),.055,math.sin(theta)]);fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R=np.stack([right,down,fw]);ray=np.stack([(X+.5-W/2)/f,(Y+.5-H/2)/f,np.ones((H,W))],-1)@R;src=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(src,axis=-1);u=(np.arctan2(src[...,0],-src[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(src[...,1]/norm,-1,1))/np.pi
 def sample(a,mode):return cv2.remap(a,(u*a.shape[1]-.5).astype('f4'),(v*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 rgb=sample(np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB')),cv2.INTER_LINEAR);L=sample(np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png'))),cv2.INTER_NEAREST);veg=cv2.erode((L==8).astype('u1'),np.ones((5,5),'u1'))>0;sky=cv2.erode((L==10).astype('u1'),np.ones((5,5),'u1'))>0;static=cv2.erode(np.isin(L,[0,1,2,3,8,10]).astype('u1'),np.ones((5,5),'u1'))>0
 k=f'canopy-reserve-{j}';Image.fromarray(rgb).save(o/(k+'-ref-private.png'))
 for label,m in [('veg',veg),('sky',sky),('static',static)]:Image.fromarray(m.astype('u1')*255).save(o/(k+'-'+label+'-mask.png'))
 row={'case':k,'id':q['id'],'role':q['role'],'cameraWorldM':q['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'resolution':[W,H],'intrinsics':[f,f,W/2,H/2],'vegPixels':int(veg.sum()),'skyPixels':int(sky.sum()),'staticPixels':int(static.sum())};rows.append(row);I=rgb.copy();I[~veg]=np.uint8(I[~veg]*.35);im=Image.fromarray(I);im.thumbnail((512,384));x=j%3*512;y=j//3*410;proof.paste(im,(x,y));g.text((x+4,y+387),k+f' z={q["cameraLocalM"][2]:.1f}m',fill='white')
(o/'cases-private.json').write_text(json.dumps(rows,indent=2));(o/'holdouts-1415-public.json').write_text(json.dumps({'cases':[{k:v for k,v in q.items() if k not in ('id','cameraWorldM','rotationWorldToCamera','intrinsics')} for q in rows],'limits':'Predeclared native whole-camera appearance reserves and fixed semantic masks.'},indent=2));proof.save(o/'canopy-masks-1415-private.jpg',quality=94);print([(q['case'],q['vegPixels'],q['skyPixels']) for q in rows],flush=True)
