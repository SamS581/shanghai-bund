"""Rectify native 7680x3840 training-only static floor samples close to nadir.
Exclude non-ground/dynamic labels and choose low-frequency-uniform patches;
retain relative actual granular detail, not absolute dusk illumination."""
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');out=p/'native-grain-495';out.mkdir(exist_ok=True);g=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];poses=json.load(open('capture/poses.json'))['poses']
cv2.setNumThreads(1)
def ground(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for k in g['planeBands']:
  a,b,c=k['planeYXZ'];lo,hi=k['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def xy(P,C,R,w,h):
 r=(P-C)@R;N=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/N,-1,1))/np.pi)*h-.5).astype('f4')
N=160;span=.55;axis=(np.arange(N)+.5)/N*span-span/2;X,Z=np.meshgrid(axis,axis);results=[]
for z0 in [-180,-90,-30,40,90,145,210,270]:
 q=min([q for q in poses if q['role']=='train'],key=lambda q:abs(q['cameraLocalM'][2]-z0));C=np.array(q['cameraLocalM']);R=np.asarray(q['rotationCameraToWorld']);lab=np.array(Image.open(Path('capture/train')/(q['id']+'-labels.png')));im=np.array(Image.open(Path('full-originals')/(q['id']+'.jpg')).convert('RGB'));best=[]
 for dx in [-2.,-1.,0,1.,2.]:
  for dz in [-2.,-1.,0,1.,2.]:
   x=C[0]+dx+X;z=C[2]+dz+Z;P=np.stack([x,ground(x,z),z],-1);u,v=xy(P,C,R,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=np.isin(lbl,[0,1]).mean()
   if valid<.995:continue
   u,v=xy(P,C,R,im.shape[1],im.shape[0]);J=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);L=(J.astype('f4')/255.)**2.2;L=L@np.array([.2126,.7152,.0722],'f4');B=cv2.GaussianBlur(L,(0,0),14);ratio=L/np.maximum(B,.005);sigma=ratio.std();low=B.std()/max(B.mean(),.005);edge=np.mean(np.abs(np.diff(B,axis=0)))+np.mean(np.abs(np.diff(B,axis=1)));sat=np.mean((J<25)|(J>235))
   if low>.075 or sat>.015 or sigma<.012 or sigma>.28:continue
   score=low+edge*5+abs(sigma-.085)*.15
   best.append((score,J,ratio,dx,dz,sigma,low))
 if not best:continue
 score,J,ratio,dx,dz,sigma,low=min(best,key=lambda a:a[0]);i=len(results);Image.fromarray(J).save(out/f'raw-{i}.png');np.save(out/f'ratio-{i}.npy',ratio.astype('f4'));results.append({'station':float(C[2]),'source':q['id'],'sampleOffsetM':[dx,dz],'score':float(score),'relativeRMS':float(sigma),'lowFrequencyRMS':float(low),'sample':i})
 print(z0,len(best),results[-1],flush=True)
sheet=Image.new('RGB',(4*256,((len(results)+3)//4)*282),'#1a232d');dr=ImageDraw.Draw(sheet)
for i,q in enumerate(results):x=i%4*256;y=i//4*282;sheet.paste(Image.open(out/f'raw-{i}.png').resize((256,256)),(x,y+26));dr.text((x+5,y+5),f'{i} | station {q["station"]:.1f}m',fill='white')
sheet.save(out/'samples.jpg',quality=92);(out/'report.json').write_text(json.dumps({'samples':results,'patchExtentM':span,'nativeTexelM':span/N,'source':'Mapillary andreymaznyak, filipb CC BY-SA 4.0; training captures only','limits':'Static mask and uniformity candidate selection. High-frequency residual for repeated material only, not direct surface appearance or BRDF.'},indent=2))
