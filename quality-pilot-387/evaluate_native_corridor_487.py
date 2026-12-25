"""Fixed whole-photo withheld views selected only by z quantile, no pixels
used in fitting. Compare previous atlas and native corridor consensus on
identical confirmed ground support and report brightness and gradient error.
Ground intersection solves the same blended terrain as the WebGL viewer."""
import json,cv2,numpy as np,sys
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);tile=sys.argv[1] if len(sys.argv)>1 else 'tile-09';root=Path('release382/Full-scene');o=Path('corridor-paving-487-'+tile);m=json.load(open(root/'scene-manifest.json'));r=json.load(open(o/'report.json'));spec=next(t for t in m['coherentPavement']['tiles'] if t['tile']==tile);old=np.array(Image.open(root/spec['file']).convert('RGBA'),'f4')/255;new=[np.array(Image.open(o/f).convert('RGBA'),'f4')/255 for f in ['paving-15mm-consensus.png','paving-15mm-sharp.png']];g=m['pavement'];poses=json.load(open('capture/poses.json'))['poses'];x0,z0,x1,z1=r['boundsXZ'];available=[q for q in poses if q['role']=='holdout' and z0-2<q['cameraLocalM'][2]<z1+2];assert len(available)>=2,len(available);views=[]
for frac in ([.10,.50,.90] if len(available)>=3 else [.28,.72]):
 z=z0+(z1-z0)*frac;q=min([v for v in available if v not in views],key=lambda p:abs(p['cameraLocalM'][2]-z));views.append(q)
S=640;fov=75.;f=S/2/np.tan(np.radians(fov/2));Y,X=np.mgrid[:S,:S].astype('f4');fw=np.array([1.,-.55,0.]);fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);d=np.stack([(X+.5-S/2)/f,(Y+.5-S/2)/f,np.ones_like(X)],-1)@R;quat=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
def ground(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for q in g['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(v,w,h):
 nn=np.linalg.norm(v,axis=-1);return ((np.arctan2(v[...,0],-v[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(v[...,1]/nn,-1,1))/np.pi)*h-.5).astype('f4')
def sample(im,bounds,tex,P):
 a,b,*_=bounds;u=((P[...,0]-a)/tex-.5).astype('f4');v=((P[...,2]-b)/tex-.5).astype('f4');return cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
res=[];grid=Image.new('RGB',(1200,len(views)*325),'#222');dr=ImageDraw.Draw(grid);cases=[]
for i,q in enumerate(views):
 C=np.array(q['cameraLocalM']);t=(ground(C[0],C[2])-C[1])/np.minimum(-1e-4,d[...,1]);t=np.clip(t,0,30)
 for _ in range(6):
  P=C+t[...,None]*d;tt=(ground(P[...,0],P[...,2])-C[1])/np.minimum(-1e-4,d[...,1]);t=np.clip(tt,0,30)
 P=C+t[...,None]*d;residual=abs(P[...,1]-ground(P[...,0],P[...,2]));role=q;ray=d@np.array(role['rotationCameraToWorld']);im=np.asarray(Image.open('capture/holdout/'+q['id']+'-rgb.webp').convert('RGB'));u,v=project(ray,im.shape[1],im.shape[0]);ref=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255;lab=np.asarray(Image.open('capture/holdout/'+q['id']+'-labels.png'));lu,lv=project(ray,lab.shape[1],lab.shape[0]);L=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),'u1')),lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);oldp=sample(old,spec['boundsXZ'],spec['texelM'],P);p=[sample(im,r['boundsXZ'],r['texelM'],P) for im in new];mask=(d[...,1]<-.05)&(t>0)&(t<13)&(residual<.001)&np.isin(L,[0,1])&(dy==0)&(oldp[...,3]>.995)&(p[0][...,3]>.995)&(p[1][...,3]>.995);mask=cv2.erode(np.uint8(mask),np.ones((5,5),'u1'))>0;assert mask.sum()>1000,mask.sum();refY=ref@np.array([.2126,.7152,.0722]);gr=np.stack([cv2.Sobel(refY,-1,1,0,ksize=3),cv2.Sobel(refY,-1,0,1,ksize=3)],-1);metrics=[]
 for ab in [oldp,*p]:
  rgb=ab[...,:3];gy=rgb@np.array([.2126,.7152,.0722]);gg=np.stack([cv2.Sobel(gy,-1,1,0,ksize=3),cv2.Sobel(gy,-1,0,1,ksize=3)],-1);metrics.append({'MAE':float(abs(ref-rgb)[mask].mean()),'gradientMAE':float(abs(gr-gg)[mask].mean()),'gradientRMS':float(np.sqrt(np.mean(gg[mask]**2)))})
 res.append({'holdoutOrdinal':i,'cameraZ':float(C[2]),'fixedPixels':int(mask.sum()),'oldConsensusSharp':metrics});name=f'{tile}-held-{i}';cases.append({'label':name,'mode':'dusk','view':{'name':name,'cameraWorldM':C.tolist(),'quatWXYZ':quat.tolist()},'fov':fov});Image.fromarray(np.uint8(ref*255+.5)).resize((192,192),Image.Resampling.LANCZOS).save(o/(name+'-ref.png'));mm=cv2.resize(np.uint8(mask)*255,(192,192),interpolation=cv2.INTER_NEAREST);Image.fromarray(cv2.erode(mm,np.ones((3,3),'u1'))).save(o/(name+'-mask.png'))
 for j,(rgb,label) in enumerate(zip([ref,oldp[...,:3],p[0][...,:3],p[1][...,:3]],['Withheld photo','Prior 2.5cm','15mm consensus','15mm sharp'])):
  im=Image.fromarray(np.uint8(np.clip(np.where(mask[...,None],rgb,.16),0,1)*255)).resize((300,300),Image.Resampling.LANCZOS);grid.paste(im,(j*300,i*325+24));dr.text((j*300+4,i*325+4),label,fill='white')
 print(i,int(mask.sum()),metrics,flush=True)
grid.save(o/'appearance-holdout.jpg',quality=94);(o/'cases.json').write_text(json.dumps(cases,indent=2));report={'views':res,'meanMAE':[float(np.mean([q['oldConsensusSharp'][j]['MAE'] for q in res])) for j in range(3)],'meanGradientMAE':[float(np.mean([q['oldConsensusSharp'][j]['gradientMAE'] for q in res])) for j in range(3)],'limits':f'{len(views)} independently withheld whole photos selected geometrically only, fixed supported pavement mask; CPU evaluation not actual browser.'};(o/'appearance-report.json').write_text(json.dumps(report,indent=2));print(report)
