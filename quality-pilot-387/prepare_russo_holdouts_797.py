"""Two frozen complete-photo holdouts aimed at the Russo front; never use
these colors for fitting or source material. Fixed geometry ROI and semantic
building-only mask (excludes people/trees/sky)."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'russo-797-actual';d.mkdir(exist_ok=True);hold=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];m=json.load(open(p/'russo-front-792/window-axes-792-private.json'));b=json.load(open(p/'russo-front-792/bake-795-private.json'));C0=np.array(m['centerXZ']);a=np.deg2rad(m['orientationEastDeg']);N=np.array([np.sin(a),-np.cos(a)]);target=np.array([C0[0],7.0,C0[1]]);n0,n1=b['alongRangeM'];corners=np.array([[(C0+N*n)[0],y,(C0+N*n)[1]] for n,y in [(n0,13.3),(n1,13.3),(n1,-1.8),(n0,-1.8)]]);W=H=512;FOV=48.;f=.5/np.tan(np.deg2rad(FOV/2));x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);v=np.stack([(x/W-.5)/f,(y/H-.5)/f,np.ones((H,W))],-1);v/=np.linalg.norm(v,axis=-1,keepdims=True);rows=[]
for z in [29.97,49.75]:
 q=min(hold,key=lambda x:abs(x['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);a=v@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);vv=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi;im=np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];img=cv2.remap(im,(u*w-.5).astype('f4'),(vv*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 case=f'russo-{z:g}';Image.fromarray(img).save(d/(case+'-ref-private.png'));t=(corners-C)@R.T;uv=(t[:,:2]/t[:,2:]*f+.5)*W;mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.round(uv).astype('i4')],255);mask=cv2.erode(mask,np.ones((3,3),'u1'));L=Path('capture/holdout')/(q['id']+'-labels.png')
 if L.exists():
  lab=np.asarray(Image.open(L));l=cv2.remap(lab,(u*lab.shape[1]-.5).astype('f4'),(vv*lab.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);mask&=np.uint8(l==2)*255
 Image.fromarray(mask).save(d/(case+'-roi-private.png'));rows.append(dict(key=case,role='holdout',sourceId=q['id'],cameraWorldM=C.tolist(),rotationWorldToCamera=R.tolist(),fov=FOV,imageSize=[W,H],fixedROIPixels=int((mask>0).sum()),semanticMaskAvailable=L.exists()))
assert len(set(q['sourceId'] for q in rows))==len(rows);(d/'cases-private.json').write_text(json.dumps(rows,indent=2));print([(q['key'],q['fixedROIPixels'],q['semanticMaskAvailable']) for q in rows])
