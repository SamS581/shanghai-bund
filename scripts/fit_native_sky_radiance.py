"""Robust smooth sky radiance from observed training sky only.
Removes skyline-shaped semantic leakage from environment map; never infer
new building geometry. Dusk atmosphere is a low-frequency fit, not a scan.
"""
import argparse,io,json,zipfile
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.special import sph_harm_y
from scipy.ndimage import gaussian_filter

def basis(az,theta,degree):
 return np.stack([f for l in range(degree+1) for m in range(0,l+1) for f in ([sph_harm_y(l,m,theta,az).real] if m==0 else [sph_harm_y(l,m,theta,az).real,sph_harm_y(l,m,theta,az).imag])],axis=-1)

def main():
 p=argparse.ArgumentParser();p.add_argument('sky',type=Path);p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
 rgba=np.asarray(Image.open(a.sky/'observed-sky.png').convert('RGBA'));old=np.asarray(Image.open(a.sky/'sky-environment.png').convert('RGB'));H,W=rgba.shape[:2]
 az,th=np.meshgrid((np.arange(W)+.5)/W*2*np.pi,(np.arange(H)+.5)/H*np.pi)
 # Fit only the valid upper hemisphere. Use a hard erosion so isolated skyline fragments
 # have negligible influence, and robust residual reweighting for remaining outliers.
 mask=cv2.erode(np.uint8(rgba[...,3]>128),np.ones((9,9),np.uint8))>0;mask&=th<np.pi/2-.035
 sample=mask&(np.indices(mask.shape)[0]%4==0)&(np.indices(mask.shape)[1]%4==0)
 X=basis(az[sample],th[sample],5);Y=rgba[sample,:3]/255.;weights=np.ones(len(Y))
 penalty=np.array([.003*(1+l*l) for l in range(6) for _ in range(2*l+1)])
 for _ in range(5):
  coeff=np.linalg.solve(X.T@(X*weights[:,None])+np.diag(penalty),X.T@(Y*weights[:,None]));r=np.linalg.norm(X@coeff-Y,axis=1);s=max(.006,np.median(r)*1.4826);weights=np.minimum(1,2*s/np.maximum(r,1e-5))
 # Clamp the lower hemisphere to horizon color, gently darken below it.
 pred=np.empty((H,W,3),np.float32)
 for i in range(0,H,32):
  t=np.minimum(th[i:i+32],np.pi/2-np.deg2rad(5));pred[i:i+32]=np.clip(basis(az[i:i+32],t,5)@coeff,0,1)
 # Suppress unsupported green extrapolation; the actual dusk sky is blue or warm pink/yellow.
 pred[...,1]=np.minimum(pred[...,1],np.maximum(pred[...,0],pred[...,2])+.012)
 lower=np.clip((th-np.pi/2)/(np.pi/2),0,1);pred=pred*(1-.22*lower[...,None])
 new=np.uint8(np.clip(pred*255+.5,0,255));Image.fromarray(new).save(a.out/'sky-environment.png',compress_level=3)
 # Compare training-only fitted sky to wholly withheld pano sky. Erode labels and
 # use only sky above 6deg to avoid building borders, where masks are uncertain.
 res=[]
 with zipfile.ZipFile(a.capture) as z:
  allposes=json.load(z.open('poses.json'))['poses']
  skyold=old.astype(np.float32)/255;skynew=new.astype(np.float32)/255
  for q in allposes:
   if q['role']!='holdout':continue
   id=q['id'];lab=np.asarray(Image.open(io.BytesIO(z.read('holdout/'+id+'-labels.png'))));w,h=768,384
   label=cv2.resize(lab,(w,h),interpolation=cv2.INTER_NEAREST)
   with Image.open(a.originals/(id+'.jpg')) as im:rgb=np.asarray(im.convert('RGB').resize((w,h),Image.Resampling.BOX),np.float32)/255
   u,v=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/w,(np.arange(h,dtype=np.float32)+.5)/h);az2=u*2*np.pi;el=(.5-v)*np.pi;local=np.stack([np.cos(el)*np.sin(az2),np.sin(el),-np.cos(el)*np.cos(az2)],-1)
   ray=local@np.asarray(q['rotationCameraToWorld'],np.float32).T;U=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*W/(2*np.pi)-.5;V=(.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi)*H-.5
   k=(cv2.erode(np.uint8(label==10),np.ones((7,7),np.uint8))>0)&(ray[...,1]>.104);assert k.sum()>100
   p0=cv2.remap(skyold,U.astype(np.float32),V.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);p1=cv2.remap(skynew,U.astype(np.float32),V.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
   rep={'photoId':id,'skyPixels':int(k.sum()),'previousMAE':float(np.mean(abs(p0-rgb)[k])),'smoothMAE':float(np.mean(abs(p1-rgb)[k]))};res.append(rep)
 report={'source':json.load(open(a.sky/'manifest.json'))['source'],'fittedTrainingRays':len(Y),'degree':5,'fitMedianRGBResidual':float(np.median(np.abs(X@coeff-Y))),'holdouts':res,'priorMAE':float(np.mean([v['previousMAE'] for v in res])),'smoothMAE':float(np.mean([v['smoothMAE'] for v in res])),'limits':'Smooth atmosphere fit from observed training sky; reduced high-frequency skyline leakage; horizon extrapolation clamped to 5 deg and unsupported green tint limited; below-horizon inferred. Not a day/night relight.'}
 (a.out/'manifest.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='holdouts'},flush=True)
if __name__=='__main__':main()
