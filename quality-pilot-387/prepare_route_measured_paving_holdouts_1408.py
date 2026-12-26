"""Predeclare six actual whole-panorama appearance reserves across full
route, with geometry-defined rectilinear camera crop aimed at ground.
No reserved source appearance in line/stripe/reflectance fits. Fixed
semantic static ground and actual navigation-corridor masks for rendering."""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');o=p/'route-native-joints-1399/holdout-1408';o.mkdir(exist_ok=True);Q=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);W,H=768,512;f=W/(2*np.tan(np.deg2rad(82/2)));Y,X=np.mgrid[:H,:W];cases=[];cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(R,w,h):
 n=np.linalg.norm(R,axis=-1);return ((np.arctan2(R[...,0],-R[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(R[...,1]/np.maximum(n,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
# Independent geometry-only nearest camera positions in broad route
# zones. Do not choose based on photographic appearance or candidate.
stations=[-187,-145,-32,48,152,238,280];used=set();proof=Image.new('RGB',(3*512,3*380),'#202020');dr=ImageDraw.Draw(proof)
for j,station in enumerate(stations):
 q=min((q for q in Q if q['id'] not in used),key=lambda q:abs(q['cameraLocalM'][2]-station));used.add(q['id']);C=np.array(q['cameraLocalM']);z=C[2];sgn=-1 if z>250 else 1;targetz=float(np.clip(z+sgn*7,E[0,0],E[-1,0]));targetx=float(np.interp(targetz,E[:,0],E[:,1]));fw=np.array([targetx-C[0],gy(targetx,targetz)-C[1]-.35,targetz-z]);fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R=np.stack([right,down,fw]);ray=np.stack([(X+.5-W/2)/f,(Y+.5-H/2)/f,np.ones((H,W))],-1)@R;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);src=ray@np.asarray(q['rotationCameraToWorld'])
 path=Path('native-route-holdout')/(q['id']+'.jpg');assert path.exists(),path;im=cv2.imread(str(path));u,v=project(src,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1];L=np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));u,v=project(src,L.shape[1],L.shape[0]);lab=cv2.remap(L,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((L>=11)&(L<=18)),np.ones((9,9),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 t=(C[1]-gy(C[0],C[2]))/np.maximum(-ray[...,1],.02)
 for i in range(6):
  P=C+t[...,None]*ray;t=(C[1]-gy(P[...,0],P[...,2]))/np.maximum(-ray[...,1],.02)
 P=C+t[...,None]*ray;pc=np.interp(P[...,2],E[:,0],E[:,1]);valid=(ray[...,1]<-.10)&(t>1.3)&(t<11)&np.isin(lab,[0,1])&(dy==0)&(abs(P[...,1]-gy(P[...,0],P[...,2]))<.006)&(abs(P[...,0]-pc)<3.65)&(P[...,2]>=E[0,0])&(P[...,2]<=E[-1,0]);valid=cv2.erode(valid.astype('u1'),np.ones((5,5),'u1'))>0
 name=f'reserve-{j:02d}';Image.fromarray(rgb).save(o/(name+'-ref-private.png'));Image.fromarray(valid.astype('u1')*255).save(o/(name+'-mask.png'));case={'case':name,'sourceRole':q['role'],'sourceId':q['id'],'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'resolution':[W,H],'intrinsics':[f,f,W/2,H/2],'staticGroundPixels':int(valid.sum()),'stationM':float(z),'sourceCameraOnly':True};cases.append(case);print(case['case'],round(z,1),int(valid.sum()),flush=True)
 a=rgb.copy();a[~valid]=np.uint8(a[~valid]*.25);im=Image.fromarray(a);im.thumbnail((512,345));x=j%3*512;y=j//3*380;proof.paste(im,(x,y));dr.text((x+3,y+350),f'{name} z={z:.1f}m static pixels {int(valid.sum())}',fill='white')
(o/'cases-private.json').write_text(json.dumps(cases,indent=2));(o/'fixed-mask-1408-public.json').write_text(json.dumps({'cases':[{'case':c['case'],'stationM':c['stationM'],'staticGroundPixels':c['staticGroundPixels']} for c in cases],'limits':'Whole panorama appearance-reserve source geometry, source-defined semantic static ground mask and fixed rectilinear camera. No candidate-dependent selection.'},indent=2));proof.save(o/'fixed-masks-1408-private.jpg',quality=94)
