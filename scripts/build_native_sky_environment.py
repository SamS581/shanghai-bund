"""World-direction sky environment from actual calibrated training panoramas.
Observed sky uses multiple mutually agreeing colors; missing rays receive smooth
nearest-color continuation explicitly labeled inferred. No invented buildings.
"""
import argparse,io,json,warnings,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt,gaussian_filter
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('out',type=Path);p.add_argument('--width',type=int,default=2048);p.add_argument('--count',type=int,default=12);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(2)
 W=a.width;H=W//2;yy,xx=np.meshgrid((np.arange(H,dtype=np.float32)+.5)/H,(np.arange(W,dtype=np.float32)+.5)/W,indexing='ij');az=xx*2*np.pi;el=(.5-yy)*np.pi;world=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
 with zipfile.ZipFile(a.capture) as z:
  train=sorted([q for q in json.load(z.open('poses.json'))['poses'] if q['role']=='train'],key=lambda r:r['cameraLocalM'][2]);ids=[train[int(i)] for i in np.linspace(0,len(train)-1,a.count)];samples=[]
  for q in ids:
   id=q['id'];rgb=np.asarray(Image.open(a.originals/(id+'.jpg')).convert('RGB'));lab=np.asarray(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))));ray=world@np.array(q['rotationCameraToWorld'],np.float32);r=np.linalg.norm(ray,axis=-1)
   u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(ray[...,1]/r,-1,1))/np.pi
   label=cv2.remap(lab,(u*lab.shape[1]-.5).astype(np.float32),(v*lab.shape[0]-.5).astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
   col=cv2.remap(rgb,(u*rgb.shape[1]-.5).astype(np.float32),(v*rgb.shape[0]-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)
   col[(label!=10)|(world[...,1]<.012)]=np.nan;samples.append(col);print(id,'observed',np.isfinite(col[...,0]).sum(),flush=True)
 s=np.stack(samples); 
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(s,axis=0)
 good=np.isfinite(s[...,0])&(np.abs(s-med[None]).mean(-1)<18);n=good.sum(0);observed=n>=2
 val=np.nansum(np.where(good[...,None],s,np.nan),axis=0)/np.maximum(n[...,None],1)
 out=np.uint8(np.clip(val+.5,0,255));Image.fromarray(np.dstack([out,np.uint8(observed)*255])).save(a.out/'observed-sky.png',compress_level=3)
 # Azimuth wraps. Nearest observed colors for missing rays are just a smooth fallback.
 tiled=np.tile(observed,(1,3));ind=distance_transform_edt(~tiled,return_distances=False,return_indices=True);rgb=np.tile(out,(1,3,1));filled=rgb[ind[0],ind[1]][:,W:2*W].astype(np.float32)
 smooth=gaussian_filter(filled,sigma=(10,10,0),mode=('nearest','wrap','nearest'));display=np.where(observed[...,None],out,smooth)
 Image.fromarray(np.uint8(np.clip(display+.5,0,255))).save(a.out/'sky-environment.png',compress_level=3)
 meta={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; original native privacy-blurred captures','dimensions':[W,H],'sourceTrainingIds':[q['id'] for q in ids],'skyHemisphereObservedFraction':float(observed[world[...,1]>0].mean()),'fullEnvironmentObservedFraction':float(observed.mean()),'limits':'Sky colors agree across at least two training panoramas; missing rays filled with smooth color continuation (inferred). Static dusk sky only, no buildings, daylight/night not reconstructed.'}
 (a.out/'manifest.json').write_text(json.dumps(meta,indent=2));print(meta)
if __name__=='__main__':main()
