"""Reconstruct static portions of the extended calibrated March 2026 walk.
Depth is measured by multi-view consistency; masks exclude people, overlays
and visually ambiguous foliage. Calibration and scale are inherited."""
import json,sys
from pathlib import Path
import cv2,numpy as np,pycolmap as c
from scipy.ndimage import median_filter
cv2.setNumThreads(3)
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
models=json.load(open(root/'results.json'));largest=max(models,key=lambda m:m['registered_images']);r=c.Reconstruction(str(root/'sparse'/str(largest['model_id'])));align=json.load(open(sys.argv[3]));scale=align['southCorrectedScale'];A=np.array(align['southCorrectedRotation']);T=np.array(align['southCorrectedTranslation'])
lookup={int(im.name[1:-4]):im for im in r.images.values() if im.has_pose and im.name.startswith('c')}
W,H=640,360;camera=next(iter(r.cameras.values()));f,cx,cy,k=camera.params;factor=W/camera.width
K=np.array([[f*factor,0,cx*factor],[0,f*factor,cy*factor],[0,0,1.]])
dist=np.array([k,0,0,0,0]);invK=np.linalg.inv(K);maps=cv2.initUndistortRectifyMap(K,dist,None,K,(W,H),cv2.CV_32FC1)
cache={}
def read(i):
 if i not in cache:
  img=cv2.resize(cv2.imread(str(root/'images'/f'c{i:04d}.jpg')),(W,H),interpolation=cv2.INTER_AREA)
  cache[i]=cv2.remap(img,*maps,cv2.INTER_LINEAR)
 return cache[i]
def pose(i):
 p=lookup[i].cam_from_world().matrix();return p[:,:3],p[:,3]*scale
def norm(x):
 m=cv2.boxFilter(x,-1,(9,9));s=cv2.boxFilter(x*x,-1,(9,9));return (x-m)/np.sqrt(np.maximum(s-m*m,.00008))
def poly(coords):
 mask=np.zeros((H,W),np.uint8)
 for ring in coords:cv2.fillPoly(mask,[np.rint(np.array(ring)*[W,H]).astype('int32')],255)
 return cv2.remap(mask,*maps,cv2.INTER_NEAREST)>0
# Image-coordinate masks: stationary stonework and visible unobstructed pavement only.
sets={
 59:([[(.09,.16),(.22,0),(1,0),(1,1),(.14,.98)]],[]),
 63:([[(.27,.25),(.53,.04),(.78,.01),(1,0),(1,.98),(.6,.89),(.34,.75)]],[]),
 65:([[(.34,.20),(.62,.02),(1,0),(1,.89),(.51,.80),(.36,.66)]],[]),
 67:([[(.34,.20),(.61,.02),(1,0),(1,.87),(.58,.84),(.37,.63)]],[]),
 89:([[(.08,.27),(.29,.09),(.57,.12),(.82,0),(1,0),(1,1),(.01,1)]],[]),
 93:([[(.02,.38),(.20,.15),(.38,.16),(.64,.02),(1,0),(1,1),(0,1)]],[])
}
levels=1/np.linspace(1/1.1,1/55,151);outrows=[]
for ref,(wall,ground) in sets.items():
 if ref not in lookup:continue
 img=read(ref);a=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('float32')/255;rnorm=norm(a)
 texture=np.sqrt(np.maximum(cv2.boxFilter(a*a,-1,(9,9))-cv2.boxFilter(a,-1,(9,9))**2,0))
 wall,ground=poly(wall),poly(ground);mask=wall|ground;sr,tr=pose(ref)
 candidates=[]
 for src in lookup:
  if src==ref or abs(src-ref)>14:continue
  rs,ts=pose(src);rot=rs@sr.T;t=ts-rot@tr
  angle=np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)));base=np.linalg.norm(t)
  if angle<42 and .5<base<16:candidates.append((abs(base-4)+angle*.095,src,rot,t))
 imgs=[];sources=[]
 for _,src,rot,t in sorted(candidates,key=lambda x:x[0])[:6]:
  b=cv2.cvtColor(read(src),cv2.COLOR_BGR2GRAY).astype('float32')/255;m=np.ones((H,W),'uint8');m[:18,:45]=0
  if 127<=src<=139:m[int(.48*H):,int(.18*W):int(.90*W)]=0
  imgs.append((b,m,rot,t));sources.append(src)
 if len(imgs)<3:continue
 cost=np.empty((len(levels),H,W),'float32')
 for i,d in enumerate(levels):
  errors=[]
  for b,m,rot,t in imgs:
   hom=K@(rot+np.outer(t,[0.,0.,1.])/d)@invK
   v=cv2.warpPerspective(b,hom,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
   valid=cv2.warpPerspective(m,hom,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
   e=cv2.boxFilter(np.minimum(abs(norm(v)-rnorm),2.5),-1,(7,7));errors.append(np.where(valid,e,3.))
  e=np.sort(np.asarray(errors),axis=0);cost[i]=.4*e[0]+.6*e[1]
 ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0]
 second=np.min(np.where(np.abs(np.arange(len(levels))[:,None,None]-ix[None])<=4,np.inf,cost),0)
 conf=np.clip((second-best)/.11,0,1)*np.clip(texture/.025,0,1)*np.clip((.85-best)/.5,0,1)
 depths=levels[ix];med=median_filter(depths,5)
 valid=mask&(ix>0)&(ix<len(levels)-1)&(conf>.16)&(abs(depths-med)<np.maximum(.4,.16*med))
 im=lookup[ref];xy=[];actual=[]
 for pt in im.points2D:
  if not pt.has_point3D():continue
  xyz=r.points3D[pt.point3D_id].xyz;z=(im.cam_from_world()*xyz)[2]*scale
  q=cv2.undistortPoints(np.float32(pt.xy[None,None]*factor),K,dist,P=K).ravel();x,y=np.rint(q).astype(int)
  if 0<=x<W and 0<=y<H and valid[y,x] and z>0:xy.append((y,x));actual.append(z)
 xy=np.array(xy);actual=np.array(actual);err=abs(depths[xy[:,0],xy[:,1]]-actual) if len(xy) else np.array([])
 row={'reference':ref,'sources':sources,'masked_pixels':int(mask.sum()),'support_pixels':int(valid.sum()),'support_fraction':float(valid.sum()/mask.sum()),'sparse_samples':len(err),'median_same_source_depth_error_m':float(np.median(err)) if len(err) else None,'relative_median':float(np.median(err/actual)) if len(err) else None}
 print(row,flush=True);outrows.append(row)
 np.savez_compressed(out/f'dense-{ref}.npz',rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB),depth=depths,confidence=conf,mask=mask,wall=wall,ground=ground,valid=valid,K=K,R=sr,t=tr,A=A,T=T,scale=scale)
 preview=cv2.applyColorMap(np.uint8(np.clip((depths-1.1)/45,0,1)*255),cv2.COLORMAP_TURBO);preview[~valid]=0;cv2.imwrite(str(out/f'depth-{ref}.jpg'),preview)
 (out/'dense-results.json').write_text(json.dumps(outrows,indent=2))
