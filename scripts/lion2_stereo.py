"""Depth evidence for visual hull refinement from calibrated lion footage."""
import sys,json
from pathlib import Path
import cv2,numpy as np,pycolmap as c
from scipy.ndimage import median_filter
root=Path(sys.argv[1]);model=c.Reconstruction(sys.argv[2]);cam=model.cameras[1];f,cx,cy,k=cam.params;K=np.array([[f/2,0,cx/2],[0,f/2,cy/2],[0,0,1.]]);dist=np.array([k,0,0,0,0]);W,H=640,360;ik=np.linalg.inv(K);maps=cv2.initUndistortRectifyMap(K,dist,None,K,(W,H),cv2.CV_32FC1)
ims={int(Path(im.name).stem):im for im in model.images.values() if im.has_pose}
def read(i):
 a=cv2.resize(cv2.imread(str(root/'lion-frames'/f'{i:03d}.jpg')),(W,H),interpolation=cv2.INTER_AREA)
 m=cv2.imread(str(root/'lion-masks'/f'{i:03d}-clean.png'),0)
 return cv2.remap(a,*maps,cv2.INTER_LINEAR),cv2.remap(m,*maps,cv2.INTER_NEAREST)>0
def pose(i):
 a=ims[i].cam_from_world().matrix();return a[:,:3],a[:,3]
def norm(x):
 m=cv2.boxFilter(x,-1,(9,9));s=cv2.boxFilter(x*x,-1,(9,9));return (x-m)/np.sqrt(np.maximum(s-m*m,.00008))
stats=[]
objectpoints=np.load(root/'lion-points.npz')['object']
for ref,srcs in [(20,[16,18,22,24,26]),(28,[24,26,30,32,34])]:
 a,mask=read(ref);ga=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('float32')/255;gn=norm(ga);texture=np.sqrt(np.maximum(cv2.boxFilter(ga*ga,-1,(9,9))-cv2.boxFilter(ga,-1,(9,9))**2,0));R,t=pose(ref);q=objectpoints@R.T+t;lo,hi=np.percentile(q[q[:,2]>0,2],[1,99]);levels=1/np.linspace(1/max(.7,lo*.8),1/(hi*1.15),101)
 sources=[]
 for i in srcs:
  b,m=read(i);rr,tt=pose(i);rot=rr@R.T;trans=tt-rot@t;sources.append((cv2.cvtColor(b,cv2.COLOR_BGR2GRAY).astype('float32')/255,m.astype('uint8'),rot,trans))
 cost=np.empty((len(levels),H,W),'float32')
 for j,z in enumerate(levels):
  e=[]
  for b,m,rot,trans in sources:
   hom=K@(rot+np.outer(trans,[0,0,1.])/z)@ik
   warp=cv2.warpPerspective(b,hom,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
   v=cv2.warpPerspective(m,hom,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
   e.append(np.where(v,cv2.boxFilter(np.minimum(abs(norm(warp)-gn),2.5),-1,(7,7)),3.))
  a=np.sort(np.array(e),axis=0);cost[j]=.4*a[0]+.6*a[1]
  if j%25==0:print(ref,j,flush=True)
 ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0];second=np.min(np.where(np.abs(np.arange(len(levels))[:,None,None]-ix[None])<=3,np.inf,cost),0)
 conf=np.clip((second-best)/.10,0,1)*np.clip(texture/.025,0,1)*np.clip((.85-best)/.5,0,1);depth=levels[ix];md=median_filter(depth,5)
 ok=mask&(conf>.24)&(ix>0)&(ix<len(levels)-1)&(abs(depth-md)<.12)
 # Cross-check against triangulated sparse features on the same object.
 actual=[];pred=[]
 for p in ims[ref].points2D:
  if not p.has_point3D():continue
  xy=cv2.undistortPoints(np.float32(p.xy[None,None]/2),K,dist,P=K).ravel();x,y=np.rint(xy).astype(int)
  if 0<=x<W and 0<=y<H and ok[y,x]:
   z=(ims[ref].cam_from_world()*model.points3D[p.point3D_id].xyz)[2]
   if z>0:actual.append(z);pred.append(depth[y,x])
 actual=np.array(actual);pred=np.array(pred);entry={'frame':ref,'support_pixels':int(ok.sum()),'support_fraction':float(ok.sum()/mask.sum()),'same_source_sparse_count':len(actual),'median_relative_difference':float(np.median(abs(actual-pred)/actual)) if len(actual) else None}
 stats.append(entry);print(entry,flush=True)
 np.savez_compressed(root/f'lion-depth-{ref}.npz',depth=depth,ok=ok,confidence=conf,K=K,R=R,t=t)
(root/'lion-depth-stats.json').write_text(json.dumps(stats,indent=2))
