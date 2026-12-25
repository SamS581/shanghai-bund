"""CPU multiview depth for the *far* north/south-east river context, not a
panoramic shell. Calibrated original training panoramas share world-oriented
perspective crops. Plane sweeps with widely separated reference cameras;
independent anchor depth agreement is required for accepted points.
No held-out panoramas are used. All output is candidate geometry."""
import numpy as np,cv2,json,time,sys
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'longitudinal-far-hires-1003';d.mkdir(exist_ok=True)
poses=[x for x in json.load(open('capture/poses.json'))['poses'] if x['role']=='train']
W,H=1280,640;F=W/(2*np.tan(np.deg2rad(49)));ys,xs=np.mgrid[:H,:W].astype('f4')
ray=np.stack(((xs+.5-W/2)/F,(ys+.5-H/2)/F,np.ones_like(xs)),axis=-1)
def choose(z):return min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z))
def crop(q,R):
 rho=ray@R;rho=rho@np.asarray(q['rotationCameraToWorld']);rho/=np.linalg.norm(rho,axis=-1,keepdims=True)
 U=np.mod(np.arctan2(rho[...,0],-rho[...,2])/(2*np.pi),1.);V=.5-np.arcsin(np.clip(rho[...,1],-1,1))/np.pi
 sid=q['id'];im=np.asarray(Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2]
 A=cv2.remap(im,(U*w-.5).astype('f4'),(V*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 L=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=L.shape[:2]
 mask=minimum_filter((L==2).astype('u1'),size=5,mode=('nearest','wrap'))>0
 B=cv2.remap(mask.astype('u1'),(U*w-.5).astype('f4'),(V*h-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 gray=cv2.cvtColor(A,cv2.COLOR_RGB2GRAY).astype('f4')/255.;mean=cv2.GaussianBlur(gray,(0,0),2.3);sd=np.sqrt(np.maximum(cv2.GaussianBlur(gray*gray,(0,0),2.3)-mean*mean,0)+.001)
 feature=np.stack([gray,np.clip((gray-mean)/sd,-3,3)],-1)
 return A,B,feature
results=[];allworld=[];allrgb=[]
for heading,sgn,anchors in [('north',-1,[-150,-20,100]),('south',1,[20,150,235])]:
 fw=np.array([.42,.065,sgn*.905]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]).astype('f4')
 keys=[choose(z) for z in [-185,-150,-100,-55,-20,20,60,100,150,190,235,285]]
 keys=list({q['id']:q for q in keys}.values())
 views={}
 for q in keys:
  A,B,G=crop(q,R);C=np.asarray(q['cameraLocalM'],dtype='f4');views[q['id']]=(C,A,B,G,q)
  Image.fromarray(A).save(d/(heading+'-'+q['id']+'-crop-private.jpg'),quality=93)
 # For each anchor use at least 6 separated references, preferring wide
 # transverse and/or axial baselines but not too near where view disparity
 # cannot constrain far depth.
 states=[]
 for z in anchors:
  q=choose(z);C,A,B,G,_=views[q['id']]
  refs=sorted([v for sid,v in views.items() if sid!=q['id'] and abs(v[0][2]-C[2])>40],key=lambda v:abs(v[0][2]-C[2]))
  refs=refs[:7];assert len(refs)>=5
  roi=B.copy();roi[ys>H*.73]=False
  y0=max(0,int(np.where(roi)[0].min())-2);y1=min(H,int(np.where(roi)[0].max())+3);h=y1-y0
  rayWorld=ray[y0:y1]@R
  depth=np.geomspace(120.,2600.,156);cost=np.empty((len(depth),h,W),np.float16);support=np.empty((len(depth),h,W),np.uint8)
  g=G[y0:y1];r0=roi[y0:y1];tm=time.time()
  # v(camera j)=R*(P-Cj), affine in anchor depth. Precompute reference
  # center deltas; clip physically implausible geometry from the walk.
  deltas=[(C-v[0])@R.T for v in refs]
  for i,D in enumerate(depth):
   pred=C+rayWorld*D
   # Only far flanking context or opposite-shore volume; not near hedges,
   # pedestrians, road or existing foreground buildings.
   physical=(pred[...,1]>-3)&(pred[...,1]<390)&(pred[...,0]>70)&((sgn*pred[...,2]>230)|(pred[...,0]>420))
   st=[];valids=[]
   for (Cj,Aj,Bj,Gj,_),delta in zip(refs,deltas):
    zz=D+delta[2];u=F*(ray[y0:y1,:,0]*D+delta[0])/zz+W/2-.5
    v=F*(ray[y0:y1,:,1]*D+delta[1])/zz+H/2-.5
    u=u.astype('f4');v=v.astype('f4')
    predG=cv2.remap(Gj,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    lab=cv2.remap(Bj.astype('u1'),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
    ok=(zz>25)&lab&(u>2)&(u<W-3)&(v>2)&(v<H-3)&physical
    deltaC=.75*np.minimum(np.abs(g[...,1]-predG[...,1]),2.3)+.25*np.minimum(3*np.abs(g[...,0]-predG[...,0]),2.3)
    deltaC=cv2.boxFilter(deltaC,-1,(5,5),normalize=True)
    st.append(deltaC+np.where(ok,0.,1.25).astype('f4'));valids.append(ok)
   st=np.sort(np.stack(st),axis=0);cost[i]=st[:3].mean(0);support[i]=np.sum(valids,axis=0)
  idx=np.argmin(cost,axis=0);r,c=np.indices(idx.shape);best=cost[idx,r,c].astype('f4')
  alt=np.full(idx.shape,np.inf,'f4')
  for i in range(len(depth)):alt=np.minimum(alt,np.where(np.abs(i-idx)>=5,cost[i],np.inf).astype('f4'))
  
  # Quadratic refinement in log depth grid: avoid the coarse far-distance
  # quantization of uniform inverse depths. Reject edge/flat minima.
  i0=np.clip(idx-1,0,len(depth)-1);i1=np.clip(idx+1,0,len(depth)-1);a0=cost[i0,r,c].astype('f4');a1=cost[i1,r,c].astype('f4');den=a0-2*best+a1;frac=np.clip(.5*(a0-a1)/np.maximum(den,1e-6),-.5,.5);frac[(idx==0)|(idx==len(depth)-1)|(den<=.005)]=0.
  D=(depth[idx]*np.exp(frac*np.log(depth[1]/depth[0]))).astype('f4');med=cv2.medianBlur(D,5);mask=(best<.62)&(alt-best>.045)&(support[idx,r,c]>=3)&(np.abs(D-med)<np.maximum(10.,.055*med))&r0
  df=np.full((H,W),np.nan,'f4');good=np.zeros((H,W),bool);df[y0:y1]=D;good[y0:y1]=mask;df[~good]=np.nan
  np.savez_compressed(d/(heading+'-'+q['id']+'-unilateral-private.npz'),depth=df,unilateral=good,C=C,R=R,F=F)
  states.append((q['id'],C,A,df,good));print(heading,z,'unilateral',int(good.sum()),'s',time.time()-tm,flush=True)
 # Cross-anchor independent depth agreement. Require observation in at least
 # one other independently computed anchor surface, 7%/10m tolerance.
 for name,C,A,D,B in states:
  yy,xx=np.where(B);dep=D[yy,xx];world=C+(ray[yy,xx]@R)*dep[:,None]
  count=np.zeros(len(world),np.uint8)
  for n,Cj,Aj,Dj,Bj in states:
   if name==n:continue
   v=(world-Cj)@R.T;u=np.rint(F*v[:,0]/np.maximum(v[:,2],.01)+W/2-.5).astype('i4');z=np.rint(F*v[:,1]/np.maximum(v[:,2],.01)+H/2-.5).astype('i4')
   ok=(u>=0)&(u<W)&(z>=0)&(z<H)&(v[:,2]>30)
   u=np.clip(u,0,W-1);z=np.clip(z,0,H-1);pred=Dj[z,u];err=np.abs(pred-v[:,2]);err=np.nan_to_num(err,nan=1e7)
   for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
    alt=np.abs(Dj[np.clip(z+dy,0,H-1),np.clip(u+dx,0,W-1)]-v[:,2]);err=np.minimum(err,np.nan_to_num(alt,nan=1e7))
   count+=ok&(err<np.maximum(9.,.045*v[:,2]))
  supported=count>0;mask=np.zeros((H,W),bool);mask[yy[supported],xx[supported]]=True
  arr=np.nan_to_num(D,nan=0);col=cv2.applyColorMap(np.uint8(np.clip(arr/1800,0,1)*255),cv2.COLORMAP_TURBO)[...,::-1];col[~mask]=0
  Image.fromarray(col).save(d/(heading+'-'+name+'-cross-supported-private.png'))
  np.savez_compressed(d/(heading+'-'+name+'-depth-private.npz'),depth=D,crossSupported=mask,unilateral=B,C=C,R=R,F=F)
  results.append({'heading':heading,'anchorZ':float(C[2]),'unilateral':int(B.sum()),'crossSupported':int(supported.sum()),'crossSupportedTwice':int((count>=2).sum())})
  if supported.any():
   allworld.append(world[supported]);allrgb.append(A[yy[supported],xx[supported]])
  print('cross',heading,name,results[-1],flush=True)
if allworld:
 P=np.concatenate(allworld);color=np.concatenate(allrgb);np.savez_compressed(d/'longitudinal-world-points-private.npz',points=P,rgb=color)
report={'trainingOnly':True,'anchorViews':len(results),'points':sum(q['crossSupported'] for q in results),'views':results,'limits':'Higher-resolution (1280x640), 156 log-depth planes with sub-plane refinement in world oriented calibrated perspective plane sweep; each selected sample independently corroborated by a second anchor depth map at 4.5% or 9m tolerance, neighboring one-pixel search. Far longitudinal context only, no whole-photo holdout used, not exact complete or renderable mesh.'}
(d/'report-1003-public.json').write_text(json.dumps(report,indent=2));print(report)
