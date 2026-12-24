import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('plane',type=Path);p.add_argument('align',type=Path);p.add_argument('fit',type=Path);p.add_argument('lamps',type=Path);p.add_argument('bake',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True)
m=json.load(open(a.dataset/'manifest.json'));k=np.array(json.load(open(a.plane))['planeYXZ']);j=json.load(open(a.align));la=json.load(open(a.lamps));k2=np.array(la['targetPlane']);s,deg,dx,dz,dy=json.load(open(a.fit))['fitParameters'];anchor=np.array(j['anchorM']);ns=np.array([-k[0],1,-k[1]]);ns/=np.linalg.norm(ns);nt=np.array([-k2[0],1,-k2[1]]);nt/=np.linalg.norm(nt);cr=np.cross(ns,nt);Q=Rotation.from_rotvec(cr/max(np.linalg.norm(cr),1e-9)*np.arctan2(np.linalg.norm(cr),np.dot(ns,nt))).as_matrix();Q=Rotation.from_rotvec(-np.deg2rad(deg)*nt).as_matrix()@Q;A=np.array([anchor[0],anchor@k[:2]+k[2],anchor[1]]);B2=anchor+np.array([dx,dz]);B=np.array([B2[0],B2@k2[:2]+k2[2]+dy,B2[1]])
b=json.load(open(a.bake/'report.json'));bb=b['boundsXZ'];step=b['texelM'];mask=np.asarray(Image.open(a.bake/'day-plaza-corroborated.png'))[:,:,3]>250
out=[]
for v in m['views']:
 if v['provenance']!='public' or v['role']!='holdout':continue
 C=(np.array(v['cameraWorldM'])-A)@Q.T*s+B;R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix()@Q.T;K=np.array(v['K']);qx=Rotation.from_matrix(R).as_quat();q=qx[[3,0,1,2]].tolist();w,h=v['size'];fov=np.rad2deg(2*np.arctan(h/(2*K[1,1])));n=v['photoId']
 im=Image.open(a.dataset/'holdout/images'/v['name']).convert('RGB');im=im.crop(((w-h)//2,0,(w+h)//2,h)).resize((512,512),Image.Resampling.LANCZOS);im.save(a.out/(n+'-reference.png'));rgb=np.asarray(im);u,vv=np.meshgrid((np.arange(512)+.5)*h/512+(w-h)/2-.5,(np.arange(512)+.5)*h/512-.5);ray=np.stack([(u-K[0,2])/K[0,0],(vv-K[1,2])/K[1,1],np.ones_like(u)],-1)@R;den=ray[...,1]-k2[0]*ray[...,0]-k2[1]*ray[...,2];dd=(C[0]*k2[0]+C[2]*k2[1]+k2[2]+dy-C[1])/np.where(abs(den)>1e-6,den,1e-6);P=C+ray*dd[:,:,None];px=((P[...,0]-bb[0])/step-.5).astype('f4');pz=((P[...,2]-bb[1])/step-.5).astype('f4');ok=cv2.remap(np.uint8(mask),px,pz,cv2.INTER_NEAREST)>0;chroma=rgb.max(2).astype(float)-rgb.min(2);ok&=(dd>0)&(dd<25)&(vv>h*.58)&(vv<h*.96)&(chroma<36)&(rgb.mean(2)>42)&(rgb.mean(2)<235);Image.fromarray(np.uint8(ok)*255).save(a.out/(n+'-ground-mask.png'))
 out.append({'label':n,'view':{'name':n,'quatWXYZ':q,'cameraWorldM':C.tolist()},'fov':float(fov),'maskPixels':int(ok.sum()),'mode':'day','translate':False})
for v in out[:2]:
 q=v.copy();q['label']=q['label']+'-walk-eye';q['translate']=True;out.append(q)
for mode in ['dusk','night']:
 q=out[2].copy();q['label']=q['label']+'-'+mode;q['mode']=mode;out.append(q)
(a.out/'cases.json').write_text(json.dumps(out,indent=2));print([(v['label'],v['maskPixels']) for v in out])
