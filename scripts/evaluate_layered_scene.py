"""Depth-composited static scene: near and shared far Gaussian fields,
independently fitted pavement, actual sky radiance, and photograph-backed
water on an explicitly approximate plane. CPU reference for score/visual QA.
Only training panoramas supply water colors and sky/pavement inputs.
"""
import argparse,functools,io,json,zipfile
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
import train_photoreal_adaptive as base
from evaluate_surface_hybrid import SurfaceRaster,atlas_render
def direction_pixels(ray,w,h):
 r=np.linalg.norm(ray,axis=-1)
 u=((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32)
 v=((.5-np.arcsin(np.clip(ray[...,1]/np.maximum(r,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
 return u,v
def plane(x,z,g):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for band in g.get('planeBands',[]):
  a,b,c=band['planeYXZ'];lo,hi=band['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('nearModel',type=Path);p.add_argument('farModel',type=Path);p.add_argument('atlas',type=Path);p.add_argument('sky',type=Path);p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('route',type=Path);p.add_argument('waterTile',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);p.add_argument('--offset',nargs=3,type=float,default=[0,0,0]);a=p.parse_args();cv2.setNumThreads(2);torch.set_num_threads(4);a.out.mkdir(exist_ok=True,parents=True)
 rows,m=base.data(a.dataset,'holdout',a.side);origin=np.array(m['worldOriginM']);g=json.load(open(a.atlas/'manifest.json'));rgba=np.asarray(Image.open(a.atlas/'ground-native.png').convert('RGBA'),np.float32)/255
 sky=np.asarray(Image.open(a.sky/'sky-environment.png').convert('RGB'),np.float32)/255;water=np.asarray(Image.open(a.waterTile).convert('RGB'),np.float32)/255
 rr=json.load(open(a.route));oldGround=np.asarray(Image.open(a.route.parent.parent.parent/'public/mapillaryRoute490/ground-display.webp').convert('RGBA'),np.float32)/255;og=rr['ground'];ox,oz,*_=og['boundsXZ'];ot=og['texelM']
 with zipfile.ZipFile(a.capture) as z:
  poses={q['id']:q for q in json.load(z.open('poses.json'))['poses']};trainids=sorted({v['photoId'] for v in m['views'] if v['role']=='train'});assert all(poses[id]['role']=='train' for id in trainids);C0=np.array([poses[id]['cameraLocalM'] for id in trainids])
  # Only training original RGB; small working cache keeps memory bounded.
  @functools.lru_cache(maxsize=4)
  def acquire(id):
   rgb=np.asarray(Image.open(a.originals/(id+'.jpg')).convert('RGB'));lab=np.asarray(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))))
   dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),np.uint8));return rgb,lab,dyn
  p0,_=base.load(a.nearModel,'cpu');far,_=base.load(a.farModel,'cpu');xyz=p0['means'].detach().numpy()+origin
  ax,b,c=g['planeYXZ'];x0,z0,*_=g['boundsXZ'];q=g['texelM'];u=np.floor((xyz[:,0]-x0)/q).astype(int);v=np.floor((xyz[:,2]-z0)/q).astype(int)
  inside=(u>=1)&(u<rgba.shape[1]-1)&(v>=1)&(v<rgba.shape[0]-1);ix=np.flatnonzero(inside);inside[ix]=rgba[v[ix],u[ix],3]>.99
  remove=inside&(abs(xyz[:,1]-(ax*xyz[:,0]+b*xyz[:,2]+c))<=.18)
  # Far field is geographically separate. No near splat beyond its declared range.
  dist=np.linalg.norm(xyz-np.array(origin),axis=1);keep=~remove&(dist<180)
  combined=base.params({k:torch.cat([w.detach()[keep],far[k].detach()],0) for k,w in p0.items()},'cpu');results=[];base.TiledCPU=SurfaceRaster
  for row0 in rows:
   row=list(row0);V=row[1].copy();K=row[2];R=V[:3,:3];C=-R.T@V[:3,3]+origin+np.asarray(a.offset);V[:3,3]=-R@(C-origin);row[1]=V
   S=a.side;yy,xx=np.meshgrid(np.arange(S),np.arange(S),indexing='ij');cam=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);ray=cam@R
   u,v=direction_pixels(ray,sky.shape[1],sky.shape[0]);background=cv2.remap(sky,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
   # Actual fitted ground and conservative observed support; old completed floor is explicitly inferred.
   color,dground,actual=atlas_render(row,S,origin,g,rgba)
   dy=ray[...,1];safe=np.where(abs(dy)>1.e-8,dy,-1.e-8);lam=(plane(C[0],C[2],og)-C[1])/safe
   for _ in range(5):
    X=C[0]+ray[...,0]*lam;Z=C[2]+ray[...,2]*lam;lam=(plane(X,Z,og)-C[1])/safe
   X=C[0]+ray[...,0]*lam;Z=C[2]+ray[...,2]*lam
   old=cv2.remap(oldGround,((X-ox)/ot-.5).astype(np.float32),((Z-oz)/ot-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
   fallback=(old[...,3]>.98)&(lam>.05)&(lam<100)&~actual
   color[fallback]=old[fallback,:3];dground[fallback]=lam[fallback]
   ground=np.isfinite(dground)
   # Huangpu plane (estimated water elevation from the earlier route model).
   dt=(-5.6-C[1])/safe;P=C+dt[...,None]*ray;horiz=np.linalg.norm(P[...,[0,2]]-C[[0,2]],axis=-1)
   river=(dt>.05)&(dt<1500)&(P[...,0]>C[0]+4)&(ray[...,0]>.10)&(dt<dground)
   # Use actual water texture as close-range fallback, as in the prior route renderer.
   wu=((P[...,0]/6.5)%1*water.shape[1]-.5).astype(np.float32);wv=((P[...,2]/6.5)%1*water.shape[0]-.5).astype(np.float32)
   rip=cv2.remap(water,wu,wv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
   samples=[];valids=[]
   for ci in np.argsort(np.linalg.norm(C0-C,axis=1))[:3]:
    id=trainids[ci];q0=poses[id];rgb,lab,dyn=acquire(id);delta=P-C0[ci];dist=np.linalg.norm(delta[...,::2],axis=-1);wn=delta/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1.e-6)
    local=wn@np.array(q0['rotationCameraToWorld']);u,v=direction_pixels(local,rgb.shape[1],rgb.shape[0]);sample=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)/255
    lu,lv=direction_pixels(local,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dynamic=cv2.remap(dyn,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
    valid=(dist>38)&(dist<610)&(wn[...,0]>.20)&(wn[...,1]<-.006)&(dynamic==0)&~np.isin(lbl,[2,3,4,5,6,7,8,10])
    samples.append(sample);valids.append(valid&river)
   A=np.stack(samples);vv=np.stack(valids);weights=np.zeros_like(vv,dtype=np.float32)
   for i,j in [(0,1),(0,2),(1,2)]:
    agree=(vv[i]&vv[j])*np.clip((.13-np.max(abs(A[i]-A[j]),axis=-1))/.095,0,1);weights[i]+=agree;weights[j]+=agree
   den=weights.sum(0);actualWater=np.sum(A*weights[...,None],axis=0)/np.maximum(den[...,None],1.e-6);blend=np.clip(den/.8,0,1)*np.clip((horiz-24)/41,0,1)
   waterColor=rip*(1-blend[...,None])+actualWater*blend[...,None]
   background[ground]=color[ground];surfaceDepth=np.where(ground,dground,np.inf);background[river]=waterColor[river];surfaceDepth[river]=dt[river]
   SurfaceRaster.surface=np.ascontiguousarray(background.astype(np.float32));SurfaceRaster.depth=np.ascontiguousarray(surfaceDepth.astype(np.float32))
   with torch.no_grad():pred,tr,_=base.render(combined,row,S,'cpu','cpu',2)
   target,mask=base.get_image(row0,S,'cpu');rep=base.metrics(pred,tr,target,mask) if not any(a.offset) else {}
   rep.update(name=row[0],photoId=row[-1]['photoId'],heading=row[-1]['heading'],pitch=row[-1]['pitch'],actualPavementPixels=int(actual.sum()),inferredPavementPixels=int(fallback.sum()),waterConsensusPixels=int(((den>.5)&river).sum()),waterPlanePixels=int(river.sum()))
   results.append(rep);print(json.dumps(rep),flush=True)
   for tag,img in [('render',pred.numpy()),('reference',target.numpy()),('background',background)]:
    Image.fromarray(np.uint8(np.clip(img,0,1)*255+.5)).save(a.out/(row[0][:-4]+'-'+tag+'.jpg'),quality=93)
  agg={k:float(np.mean([r[k] for r in results])) for k in ['mae','psnr','coverage','ssim']} if not any(a.offset) else None
  report={'nearPoints':len(p0['means']),'keptNear':int(keep.sum()),'farPoints':len(far['means']),'aggregate':agg,'offset':a.offset,'views':results,'limits':'Actual training sky and water consensus; inferred water plane, close repeated water tile, and old completed ground in missing pixels. No holdout RGB used for scene. Same exact viewpoints scored only when no offset.'}
  (a.out/'metrics.json').write_text(json.dumps(report,indent=2));print(agg)
if __name__=='__main__':main()
