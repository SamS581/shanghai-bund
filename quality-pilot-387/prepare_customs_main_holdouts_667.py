"""Prepare predeclared independent whole-panorama evaluation crops of the
Customs facade. These pixels must never enter scene optimization/texture bake."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'customs-main-holdouts-667';d.mkdir(exist_ok=True);poses=json.load(open('capture/poses.json'))['poses'];hold=[q for q in poses if q['role']=='holdout'];m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));C0=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);N=np.array([np.sin(a),-np.cos(a)]);n0,n1=m['alongRangeM'];lo,hi=m['heightRangeM'];corners=np.array([[(C0+N*n)[0],y,(C0+N*n)[1]] for n,y in [(n0,hi),(n1,hi),(n1,lo),(n0,lo)]]);target=np.array([C0[0],(lo+hi)/2,C0[1]]);W=H=512;FOV=54.;f=.5/np.tan(np.deg2rad(FOV/2));x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);v=np.stack([(x/W-.5)/f,(y/H-.5)/f,np.ones((H,W))],-1);v/=np.linalg.norm(v,axis=-1,keepdims=True);rows=[]
for z in [20.3,194.,229.2]:
 q=min(hold,key=lambda x:abs(x['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);a=v@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);vv=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi;im=np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];img=cv2.remap(im,(u*w-.5).astype('f4'),(vv*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 case=f'customs-main-{z:g}';Image.fromarray(img).save(d/(case+'-ref.png'));t=(corners-C)@R.T;uv=(t[:,:2]/t[:,2:]*f+.5)*W;mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.round(uv).astype('i4')],255);mask=cv2.erode(mask,np.ones((3,3),'u1'))
 # Fixed plane ROI, no model-dependent mask. Independent actual foliage can
 # be manually excluded in a separate reference-only mask before evaluation.
 Image.fromarray(mask).save(d/(case+'-roi.png'));rows.append(dict(key=case,role='holdout',sourceId=q['id'],cameraWorldM=C.tolist(),rotationWorldToCamera=R.tolist(),fov=FOV,imageSize=[W,H],projectedWindowPlaneCorners=uv.tolist(),fixedROIPixels=int((mask>0).sum())))
(d/'cases-private.json').write_text(json.dumps(rows,indent=2));print([(q['key'],q['fixedROIPixels']) for q in rows])
