"""Infer a smooth daylight sky from actual owner training photographs in their
calibrated angular coordinate system. Observed directions use robust colors;
unobserved azimuth/elevation is an explicitly fitted extrapolation."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
def fitbasis(r):
 x,y,z=r.T;y=np.clip(y,0,1)
 return np.column_stack([np.ones_like(y),y,np.sqrt(y),y*y,x*(1-y),z*(1-y),x*z*(1-y)])
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);m=json.load(open(a.dataset/'manifest.json'));rows=[]
 for v in m['views']:
  W,H=v['size'];K=np.array(v['K']);R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();im=np.array(Image.open(a.dataset/v['role']/'images'/v['name']).convert('RGB'),np.float32)/255;mask=np.array(Image.open(a.dataset/v['role']/'masks'/(v['name']+'.png')).convert('L'))>128
  yy,xx=np.meshgrid(np.arange(8,H//2,8),np.arange(8,W-8,8),indexing='ij');r=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R;r/=np.linalg.norm(r,axis=-1,keepdims=True);c=im[yy,xx]
  safe=~cv2.dilate(mask.astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)[yy,xx];# blue sky, not pale architecture or human foreground
  good=safe&(r[...,1]>.07)&(c[...,2]>c[...,0]+.035)&(c.mean(2)>.20)&(c.mean(2)<.97)
  rows.append((v['role'],r[good],c[good]))
 X=np.concatenate([fitbasis(r) for role,r,c in rows if role=='train']);Y=np.concatenate([c for role,r,c in rows if role=='train']);assert len(X)>1000
 # Angular extrapolation regularized rather than inventing arbitrary sky.
 weights=np.ones(len(X));penalty=np.diag([.001,.12,.17,.36,2.8,2.8,4.0])
 for _ in range(5):
  C=np.linalg.solve(X.T@(weights[:,None]*X)+len(X)*.001*penalty,X.T@(Y*weights[:,None]));e=np.linalg.norm(X@C-Y,axis=1);weights=np.minimum(1,.04/np.maximum(e,1e-6))
 N,H=1024,512;u,v=np.meshgrid((np.arange(N)+.5)/N,(np.arange(H)+.5)/H);az=u*2*np.pi;el=(.5-v)*np.pi;r=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1);rgb=np.clip((fitbasis(r.reshape(-1,3))@C).reshape(H,N,3),.05,.97);Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save(a.out/'owner-day-sky.png',compress_level=4)
 errs=[]
 for role,r,c in rows:
  if role=='holdout':errs.append({'pixels':len(r),'MAE':float(np.mean(abs(np.clip(fitbasis(r)@C,0,1)-c)))})
 rep={'trainSamples':len(X),'holdout':errs,'limits':'Observed clear sky angular samples from four owner training images, smoothly extrapolated outside captured angular range. Not a measured full-sphere sky.'};(a.out/'report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if __name__=='__main__':main()
