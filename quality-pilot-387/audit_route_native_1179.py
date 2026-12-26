from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'route-source-audit-1179';d.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
cases=[(-175,'north',[0,0,-1]),(-175,'west',[-1,0,0]),(55,'north',[0,0,-1]),(55,'west',[-1,0,0]),(150,'east',[1,0,0]),(280,'south',[0,0,1]),(280,'west',[-1,0,0]),(55,'east',[1,0,0])]
W,H=1024,640;f=W/2/np.tan(np.deg2rad(46));yy,xx=np.mgrid[:H,:W];ys=(yy+.5-H/2)/f;xs=(xx+.5-W/2)/f;ray=np.stack([xs,ys,np.ones_like(xs)],-1);rows=[];proof=Image.new('RGB',(1280,4*416),'#222');draw=ImageDraw.Draw(proof)
for i,(z,h,fw0) in enumerate(cases):
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));sid=q['id'];C=np.array(q['cameraLocalM']);fw=np.array(fw0,dtype=float);rr=np.cross(fw,[0,1,0]);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);r=ray@R@np.array(q['rotationCameraToWorld']);r/=np.linalg.norm(r,axis=-1,keepdims=True);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(r[...,1],-1,1))/np.pi;im=np.array(Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB'));hh,ww=im.shape[:2];rgb=cv2.remap(im,(u*ww-.5).astype('f4'),(v*hh-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);k=f'station-{round(C[2])}-{h}';Image.fromarray(rgb).save(d/(k+'.jpg'),quality=95);g=Image.fromarray(rgb).resize((640,400));proof.paste(g,((i%2)*640,(i//2)*416));draw.text(((i%2)*640+3,(i//2)*416+400),k,fill='white');rows.append({'key':k,'id':sid,'C':C.tolist(),'R':R.tolist(),'F':f,'size':[W,H],'role':'train'})
(d/'views-private.json').write_text(json.dumps(rows,indent=2));proof.save(d/'proof-private.jpg',quality=92)
