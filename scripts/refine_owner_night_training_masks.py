"""Training-only tighter nighttime skyline masks. Fit a smooth RGB sky model
outside the manually observed silhouettes. Remove connected sky-like pixels
unless independently recovered depth protects the location. No heldout
appearance is used and original training data remains unchanged."""
import argparse,json,shutil
from pathlib import Path
import cv2,numpy as np
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('stereo',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
 m=json.load(open(a.dataset/'manifest.json'));views=[v for v in m['views'] if v['role']=='train'];dest=a.out/'train';(dest/'masks').mkdir(parents=True,exist_ok=True);report=[]
 for i,v in enumerate(views):
  name=v['name'];src=a.dataset/'train/images'/name;rgb0=np.asarray(Image.open(src).convert('RGB'));H,W=rgb0.shape[:2];scale=800/max(W,H);w,h=round(W*scale),round(H*scale);rgb=cv2.resize(rgb0,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255.;mask0=np.asarray(Image.open(a.dataset/'train/masks'/(name+'.png')).convert('L'));mask=cv2.resize(mask0,(w,h),interpolation=cv2.INTER_NEAREST)>128
  dt=np.load(a.stereo/f'depth-{i}.npz');x0,y0,x1,y1=dt['roi'];valid=np.zeros(mask.shape,np.uint8);valid[y0:y1,x0:x1]=dt['valid'];ell=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
  protected=cv2.dilate(cv2.morphologyEx(valid,cv2.MORPH_CLOSE,ell(5)),ell(9))>0
  yy,xx=np.meshgrid(np.linspace(-1,1,h,dtype=np.float32),np.linspace(-1,1,w,dtype=np.float32),indexing='ij')
  # Learn smooth actual sky from open upper image areas far from any building.
  outside=cv2.dilate(mask.astype(np.uint8),ell(11))==0;sky=outside&(yy<-.04);g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);mu=cv2.boxFilter(g,-1,(11,11));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(11,11))-mu*mu,0))
  sample=sky&(std<.055);X=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy,xx**3,yy**3],-1);A=X[sample][::5];B=rgb[sample][::5];assert len(A)>100
  wts=np.ones(len(A),np.float32)
  for _ in range(5):
   coeff=np.linalg.solve(A.T@(A*wts[:,None])+np.eye(A.shape[1])*1e-4,A.T@(B*wts[:,None]));e=np.max(abs(A@coeff-B),axis=1);wts=np.minimum(1,.045/np.maximum(e,1e-6))
  pred=np.clip(X@coeff,0,1);err=np.max(abs(pred-rgb),axis=-1)
  # Connected calm sky is excluded; protect measured, independently voted
  # depth and illuminated edges even if their colors are sky-like.
  skyLike=(err<.105)&(std<.052)&~protected;_,lab,stats,_=cv2.connectedComponentsWithStats(skyLike.astype(np.uint8));ids=np.unique(lab[(~mask)&skyLike&(yy<.4)]);ids=ids[ids>0];connected=np.isin(lab,ids)
  refined=mask&~connected;refined=cv2.morphologyEx(refined.astype(np.uint8),cv2.MORPH_CLOSE,ell(3))>0;refined&=mask
  # Dilation-free near-silhouette removal: any outer mask pixels far from
  # stereo and almost textureless under the fitted sky model are unsupported.
  edge=mask&(cv2.erode(mask.astype(np.uint8),ell(11))==0);refined&=~(edge&~protected&(std<.07)&(err<.16))
  new=cv2.resize(np.uint8(refined)*255,(W,H),interpolation=cv2.INTER_NEAREST);new=cv2.erode(new,np.ones((3,3),np.uint8));Image.fromarray(new).save(dest/'masks'/(name+'.png'))
  report.append({'sourceOrdinal':i,'before':int(mask.sum()),'after':int(refined.sum()),'measuredDepthProtected':int((protected&mask).sum()),'removed':int((mask&~refined).sum())});print(report[-1],flush=True)
  viz=np.dstack([np.uint8(rgb*255+.5),np.uint8(refined)*255]);Image.fromarray(viz,'RGBA').save(a.out/f'refined-{i}.png')
 (a.out/'manifest.json').write_text(json.dumps(m,indent=2));(a.out/'report.json').write_text(json.dumps({'views':report,'limits':'Sky fit from actual training images and protection by training-only measured dense stereo. Fine sky/brilliant halo separation approximate; retain original broad masks separately.'},indent=2))
if __name__=='__main__':main()
