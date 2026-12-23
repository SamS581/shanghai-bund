"""Multi-view, calibrated CPU plane sweep from continuous Bund video frames."""
import json,sys
from pathlib import Path
import cv2,numpy as np,pycolmap as c
from scipy.ndimage import median_filter,gaussian_filter
root=Path(sys.argv[1]);r=c.Reconstruction(str(Path(sys.argv[2])));align=json.load(open(root/'alignment.json'));scale=align['scale'];Rground=np.array(align['R']);origin=np.array(align['origin'])
lookup={int(Path(im.name).stem):im for im in r.images.values() if im.has_pose}
W,H=640,360
camera=r.cameras[1];f,cx,cy,k=camera.params;K=np.array([[f/2,0,cx/2],[0,f/2,cy/2],[0,0,1.]])
dist=np.array([k,0,0,0,0]);invK=np.linalg.inv(K);maps=cv2.initUndistortRectifyMap(K,dist,None,K,(W,H),cv2.CV_32FC1)
def read(i):
 img=cv2.resize(cv2.imread(str(root/'frames'/f'{i:03d}.jpg')),(W,H),interpolation=cv2.INTER_AREA)
 return cv2.remap(img,*maps,cv2.INTER_LINEAR)
def pose(i):
 p=lookup[i].cam_from_world().matrix();return p[:,:3],p[:,3]*scale
def norm(x):
 m=cv2.boxFilter(x,-1,(9,9));s=cv2.boxFilter(x*x,-1,(9,9));return (x-m)/np.sqrt(np.maximum(s-m*m,.00008))
def poly(coords):
 mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(coords)*W/768).astype('int32')],255);return mask
sets={
 29:([23,25,33,35,37],[(278,0),(768,0),(768,309),(465,269),(445,182),(350,176),(278,153)],[(467,305),(768,320),(768,432),(458,432)]),
 41:([35,37,45,47,49],[(350,0),(768,0),(768,300),(648,278),(568,228),(500,182),(350,166)],[(610,321),(768,320),(768,432),(605,432)]),
 49:([41,43,53,55,57],[(373,0),(768,0),(768,201),(667,204),(585,188),(492,169),(373,170)],[(571,316),(748,365),(768,366),(768,432),(543,432)])
}
# 121 inverse-depth samples over a 1-36 m working range. Use the second
# best independent source cost to resist single-view occlusions.
levels=1/np.linspace(1/1.1,1/36,121)
out=[]
for ref,(sources,wall,ground) in sets.items():
 img=read(ref);a=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('float32')/255;rnorm=norm(a)
 texture=np.sqrt(np.maximum(cv2.boxFilter(a*a,-1,(9,9))-cv2.boxFilter(a,-1,(9,9))**2,0))
 mask=(poly(wall)>0)|(poly(ground)>0);mask=cv2.remap(mask.astype('uint8'),*maps,cv2.INTER_NEAREST)>0
 sr,tr=pose(ref);imgs=[]
 for src in sources:
  rs,ts=pose(src);rot=rs@sr.T;t=ts-rot@tr
  b=cv2.cvtColor(read(src),cv2.COLOR_BGR2GRAY).astype('float32')/255
  m=np.ones((H,W),'uint8')
  # Video typography is not part of the scene. Remove it from source samples.
  if 31<=src<=47:m[int(.53*H):int(.92*H),int(.15*W):int(.85*W)]=0
  if 53<=src<=63:m[int(.56*H):int(.96*H),int(.18*W):int(.82*W)]=0
  m[:20,:48]=0
  imgs.append((b,m,rot,t))
 cost=np.empty((len(levels),H,W),'float32')
 for i,d in enumerate(levels):
  errors=[]
  for b,m,rot,t in imgs:
   hom=K@(rot+np.outer(t,[0.,0.,1.])/d)@invK
   v=cv2.warpPerspective(b,hom,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
   valid=cv2.warpPerspective(m,hom,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
   e=cv2.boxFilter(np.minimum(abs(norm(v)-rnorm),2.5),-1,(7,7))
   errors.append(np.where(valid,e,3.))
  e=np.sort(np.asarray(errors),axis=0);cost[i]=.4*e[0]+.6*e[1]
  if i%40==0:print(ref,i,flush=True)
 ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0]
 second=np.min(np.where(np.abs(np.arange(len(levels))[:,None,None]-ix[None])<=4,np.inf,cost),0)
 conf=np.clip((second-best)/.11,0,1)*np.clip(texture/.025,0,1)*np.clip((.85-best)/.5,0,1)
 depths=levels[ix];med=median_filter(depths,5)
 valid=mask&(ix>0)&(ix<len(levels)-1)&(conf>.16)&(abs(depths-med)<np.maximum(.4,.16*med))
 # Independent sparse feature comparison on the same registered video.
 im=lookup[ref];xy=[];actual=[]
 for pt in im.points2D:
  if not pt.has_point3D():continue
  xyz=r.points3D[pt.point3D_id].xyz;z=(im.cam_from_world()*xyz)[2]*scale
  q=cv2.undistortPoints(np.float32(pt.xy[None,None]/2),K,dist,P=K).ravel();x,y=np.rint(q).astype(int)
  if 0<=x<W and 0<=y<H and valid[y,x] and z>0:xy.append((y,x));actual.append(z)
 xy=np.array(xy);actual=np.array(actual)
 err=abs(depths[xy[:,0],xy[:,1]]-actual) if len(xy) else np.array([])
 row={'reference':ref,'sources':sources,'masked_pixels':int(mask.sum()),'support_pixels':int(valid.sum()),'support_fraction':float(valid.sum()/mask.sum()),'sparse_samples':len(err),'median_same_source_depth_error_m':float(np.median(err)) if len(err) else None,'relative_median':float(np.median(err/actual)) if len(err) else None}
 print(row,flush=True);out.append(row)
 np.savez_compressed(root/f'dense-{ref}.npz',rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB),depth=depths,confidence=conf,mask=mask,valid=valid,K=K,R=sr,t=tr,origin=origin,groundR=Rground,scale=scale)
 preview=cv2.applyColorMap(np.uint8(np.clip((depths-1.1)/30,0,1)*255),cv2.COLORMAP_TURBO);preview[~valid]=0;cv2.imwrite(f'/tmp/walk-dense-{ref}.png',preview)
(root/'dense-results.json').write_text(json.dumps(out,indent=2))
