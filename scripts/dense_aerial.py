"""Calibrated multi-view aerial depth sweep. Static roofs and promenade only."""
import json,sys
from pathlib import Path
import cv2,numpy as np,pycolmap as c
from scipy.ndimage import median_filter
cv2.setNumThreads(3)
r=c.Reconstruction(sys.argv[1]);root=Path(sys.argv[2]);reg=json.load(open(sys.argv[3]));out=Path(sys.argv[4]);out.mkdir(parents=True,exist_ok=True)
lookup={int(im.name[:-4]):im for im in r.images.values() if im.has_pose}
W,H=768,432;camera=r.cameras[1];f,cx,cy,k=camera.params;factor=W/camera.width
K=np.array([[f*factor,0,cx*factor],[0,f*factor,cy*factor],[0,0,1.]])
dist=np.array([k,0,0,0,0]);invK=np.linalg.inv(K);maps=cv2.initUndistortRectifyMap(K,dist,None,K,(W,H),cv2.CV_32FC1)
def read(i):
 img=cv2.resize(cv2.imread(str(root/f'{i:03d}.jpg')),(W,H),interpolation=cv2.INTER_AREA)
 return cv2.remap(img,*maps,cv2.INTER_LINEAR)
def pose(i):p=lookup[i].cam_from_world().matrix();return p[:,:3],p[:,3]
def norm(x):
 m=cv2.boxFilter(x,-1,(11,11));s=cv2.boxFilter(x*x,-1,(11,11));return (x-m)/np.sqrt(np.maximum(s-m*m,.00005))
ref=11;sources=[1,4,7,15,18,21];img=read(ref);a=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('float32')/255;rnorm=norm(a)
texture=np.sqrt(np.maximum(cv2.boxFilter(a*a,-1,(11,11))-cv2.boxFilter(a,-1,(11,11))**2,0))
# Source half-size pixels. Approximate actual shoreline and roof skyline; no water/sky.
poly=np.array([[0,190],[30,173],[95,152],[160,139],[220,149],[360,130],[520,128],[650,153],[767,145],[767,431],[128,431],[120,390],[111,350],[102,320],[87,293],[72,266],[55,245],[31,222],[0,204]],np.int32)
mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[poly],255);mask=cv2.remap(mask,*maps,cv2.INTER_NEAREST)>0
sr,tr=pose(ref);imgs=[]
for src in sources:
 rs,ts=pose(src);rot=rs@sr.T;t=ts-rot@tr;b=cv2.cvtColor(read(src),cv2.COLOR_BGR2GRAY).astype('float32')/255;m=np.ones((H,W),'uint8')
 imgs.append((b,m,rot,t))
levels=1/np.linspace(1/18,1/240,181);cost=np.empty((len(levels),H,W),'float32')
for i,d in enumerate(levels):
 errors=[]
 for b,m,rot,t in imgs:
  hom=K@(rot+np.outer(t,[0.,0.,1.])/d)@invK
  v=cv2.warpPerspective(b,hom,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
  valid=cv2.warpPerspective(m,hom,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
  err=cv2.boxFilter(np.minimum(abs(norm(v)-rnorm),2.5),-1,(9,9));errors.append(np.where(valid,err,3.))
 e=np.sort(np.asarray(errors),axis=0);cost[i]=.3*e[0]+.4*e[1]+.3*e[2]
 if i%60==0:print(i,flush=True)
ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0]
second=np.min(np.where(np.abs(np.arange(len(levels))[:,None,None]-ix[None])<=4,np.inf,cost),0)
conf=np.clip((second-best)/.10,0,1)*np.clip(texture/.022,0,1)*np.clip((.85-best)/.5,0,1)
d=levels[ix];med=median_filter(d,5);valid=mask&(ix>0)&(ix<len(levels)-1)&(conf>.13)&(abs(d-med)<np.maximum(1.0,.12*med))
xy=[];actual=[]
for p in lookup[ref].points2D:
 if not p.has_point3D():continue
 z=(lookup[ref].cam_from_world()*r.points3D[p.point3D_id].xyz)[2];q=cv2.undistortPoints(np.float32(p.xy[None,None]*factor),K,dist,P=K).ravel();x,y=np.rint(q).astype(int)
 if 0<=x<W and 0<=y<H and valid[y,x] and z>0:xy.append((y,x));actual.append(z)
xy=np.array(xy);actual=np.array(actual);err=abs(d[xy[:,0],xy[:,1]]-actual)
stats={'reference':ref,'sources':sources,'masked_pixels':int(mask.sum()),'direct_support':int(valid.sum()),'support_fraction':float(valid.sum()/mask.sum()),'same_source_sparse_samples':len(err),'median_depth_disagreement_m':float(np.median(err)*reg['scale']),'median_relative_disagreement':float(np.median(err/actual))}
print(stats,flush=True);(out/'stats.json').write_text(json.dumps(stats,indent=2))
np.savez_compressed(out/'dense.npz',rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB),depth=d,mask=mask,valid=valid,confidence=conf,K=K,R=sr,t=tr)
preview=cv2.applyColorMap(np.uint8(np.clip((d-18)/150,0,1)*255),cv2.COLORMAP_TURBO);preview[~valid]=0;cv2.imwrite(str(out/'depth.jpg'),preview)
