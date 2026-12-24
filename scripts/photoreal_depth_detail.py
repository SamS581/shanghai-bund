"""View-dependent high-frequency color recovery using learned 3D depth.
Only training image colors can contribute. The model is rendered at the actual
novel camera; its per-pixel depth and variance reject inconsistent reprojection.
No holdout image is used to create a target depth or choose training neighbors.
"""
import argparse,functools,json,math
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
def raster_depth(p,row,S):
 _,V,K,*_=row;R=V[:3,:3];t=V[:3,3];pc=p['means']@R.T+t
 z=pc[:,2];tanx=S*.5/K[0,0];tany=S*.5/K[1,1];idx=np.flatnonzero((z>.05)&(abs(pc[:,0])<z*1.4*tanx)&(abs(pc[:,1])<z*1.4*tany));cp=pc[idx];x,y,z=cp.T;fx,fy=K[0,0],K[1,1]
 uv=np.stack([fx*x/z+K[0,2],fy*y/z+K[1,2]],-1)
 J=np.zeros((len(idx),2,3),np.float32);J[:,0,0]=fx/z;J[:,1,1]=fy/z;J[:,0,2]=-fx*np.clip(x/z,-1.3*tanx,1.3*tanx)/z;J[:,1,2]=-fy*np.clip(y/z,-1.3*tany,1.3*tany)/z
 q=p['quats'][idx];q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1.e-8);A=(J@R@Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix().astype(np.float32))*np.exp(p['scales'][idx])[:,None,:];cov=A@A.transpose(0,2,1)+np.eye(2,dtype=np.float32)*.3
 a,b,c=cov[:,0,0],cov[:,0,1],cov[:,1,1];det=np.maximum(a*c-b*b,1e-10);conic=np.stack([c/det,-b/det,a/det],-1);op=1/(1+np.exp(-np.clip(p['opacities'][idx],-20,20)));nd=z/2000.;features=np.stack([nd,nd**2,np.ones_like(nd)],-1);pack=np.ascontiguousarray(np.column_stack([uv,conic,op,features,z]),np.float32);bg=np.zeros(3,np.float32);result=np.empty((S,S,3),np.float32);trans=np.empty((S,S),np.float32)
 lib=base.load_raster();handle=lib.raster_init(base.addr(pack),len(pack),S,S,16)
 try:lib.raster_forward(handle,base.addr(pack),base.addr(bg),base.addr(result),base.addr(trans),4)
 finally:lib.raster_free(handle)
 alpha=1-trans;mean=result[...,0]/np.maximum(alpha,1.e-6);var=np.maximum(result[...,1]/np.maximum(alpha,1.e-6)-mean**2,0)
 return mean*2000,np.sqrt(var)*2000,alpha
def remap(im,uv):
 return cv2.remap(im,uv[...,0].astype(np.float32),uv[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def smooth(v,l,h):
 x=np.clip((v-l)/(h-l),0,1);return x*x*(3-2*x)
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);p.add_argument('--neighbors',type=int,default=4);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1);torch.set_num_threads(4);S=a.side
 train,m=base.data(a.dataset,'train',S);held,_=base.data(a.dataset,'holdout',S);assert not {r[-1]['photoId'] for r in train}&{r[-1]['photoId'] for r in held}
 field,_=base.load(a.model,'cpu');p={k:v.detach().numpy() for k,v in field.items()}
 centers=np.array([-r[1][:3,:3].T@r[1][:3,3] for r in train]);bg=np.array([.42,.44,.47],np.float32)
 def cache_path(i):return a.out/('train-depth-'+train[i][-1]['photoId']+'.npz')
 @functools.lru_cache(maxsize=6)
 def acquire(i):
  row=train[i];path=cache_path(i)
  if path.exists():
   d=np.load(path);dep,var,alpha=d['depth'],d['sigma'],d['opacity']
  else:
   dep,var,alpha=raster_depth(p,row,S);np.savez_compressed(path,depth=dep.astype(np.float16),sigma=var.astype(np.float16),opacity=alpha.astype(np.float16));print('training depth',row[0],flush=True)
  im=np.asarray(Image.open(row[3]).convert('RGBA'),np.float32)/255;return dep.astype(np.float32),var.astype(np.float32),alpha.astype(np.float32),im
 results=[]
 for row in held:
  name,V,K,*_=row;R=V[:3,:3];t=V[:3,3];C=-R.T@t;target_depth,target_sigma,target_alpha=raster_depth(p,row,S)
  yy,xx=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32),indexing='ij');cam=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);P=(cam*target_depth[...,None])@R+C
  preds=[];ws=[]
  for i in np.argsort(np.linalg.norm(centers-C,axis=1))[:a.neighbors]:
   other=train[i];dep,var,alpha,rgb=acquire(i);Vq,Kq=other[1],other[2];q=P@Vq[:3,:3].T+Vq[:3,3];z=q[...,2];qxy=q[...,:2]/np.maximum(z[...,None],1.e-5);uv=qxy*[Kq[0,0],Kq[1,1]]+[Kq[0,2],Kq[1,2]]
   d=remap(dep,uv);sig=remap(var,uv);op=remap(alpha,uv)
   # Photo sample at original 1536 res, while depth grid uses S.
   uv0=(uv+.5)*rgb.shape[0]/S-.5;col=remap(rgb,uv0)
   tolerance=np.maximum(10,z*.022);agreement=1-smooth(abs(d-z),tolerance*.4,tolerance)
   valid=(z>50)&(col[...,3]>.99)&(op>.6)&(target_alpha>.60)
   uncertainty=(1-smooth(sig,np.maximum(10,z*.03),np.maximum(22,z*.065)))*(1-smooth(target_sigma,np.maximum(10,target_depth*.03),np.maximum(22,target_depth*.065)))
   weight=valid*agreement*uncertainty/(.5+np.linalg.norm(centers[i]-C)/12)
   preds.append(col[...,:3]);ws.append(weight)
  A=np.stack(preds);W=np.stack(ws);weights=np.zeros_like(W)
  for i in range(len(W)):
   for j in range(i+1,len(W)):
    # Two independent color/depth agreements are required.
    w=np.minimum(W[i],W[j])*(1-smooth(np.max(abs(A[i]-A[j]),axis=-1),.05,.18));weights[i]+=w;weights[j]+=w
  den=weights.sum(0);actual=(weights[...,None]*A).sum(0)/np.maximum(den[...,None],1e-6);blend=smooth(den,.10,.55)*smooth(target_alpha,.5,.9)
  with torch.no_grad():im,tr,_=base.render(field,row,S,'cpu','cpu',2)
  pred=im.numpy();T=tr.numpy();premult=pred-T[...,None]*bg;straight=np.clip(premult/np.maximum((1-T)[...,None],1e-6),0,1)
  refined=straight*(1-blend[...,None])+actual*blend[...,None];out=refined*(1-T[...,None])+T[...,None]*bg
  actualRGB=np.asarray(Image.open(row[3]).convert('RGBA').resize((S,S),Image.Resampling.BOX),np.float32)/255;valid=actualRGB[...,3]>.99;covered=valid&(target_alpha>.5);both=covered&(blend>.25);mae=lambda x,k:float(np.mean(abs(x-actualRGB[...,:3])[k])) if k.any() else None
  rep={'photoId':row[-1]['photoId'],'photoRefinementPixels':int(both.sum()),'staticCoveredPixels':int(covered.sum()),'baselineColorMAE':mae(straight,covered),'refinedColorMAE':mae(refined,covered),'baselineRefinedRegionMAE':mae(straight,both),'refinedRegionMAE':mae(refined,both),'refinementFraction':float(both.sum()/max(1,covered.sum()))}
  results.append(rep);print(rep,flush=True)
  for tag,img in [('reference',actualRGB[...,:3]),('base',pred),('refined',out),('blend',np.repeat(blend[...,None],3,axis=-1))]:
   Image.fromarray(np.uint8(np.clip(img,0,1)*255+.5)).save(a.out/(name[:-4]+'-'+tag+'.jpg'),quality=94)
 avg={k:float(np.mean([r[k] for r in results if r[k] is not None])) for k in ['baselineColorMAE','refinedColorMAE','baselineRefinedRegionMAE','refinedRegionMAE','refinementFraction']}
 report={'views':results,'aggregate':avg,'limits':'Training-only source colors, novel depth and variance from learned Gaussian field. Two agreeing sources required. Not independent surveyed geometry; source masks are support-conditioned. CPU candidate not yet browser-rendered.'};(a.out/'metrics.json').write_text(json.dumps(report,indent=2));print(avg,flush=True)
if __name__=='__main__':main()
