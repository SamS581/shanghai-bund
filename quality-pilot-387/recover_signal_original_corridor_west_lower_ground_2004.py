"""Calibrated multiview SIFT reconstruction of real west-frontage façade
landmarks from training panoramas only. Supports future source-native
physical building registration, not a dense finished textured mesh."""
import json,zipfile,io,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
from pathlib import Path
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=np.asarray([q['cameraLocalM']for q in P]);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
W=1440;H=800;f=870.;xx,yy=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(xx-W/2)/f,(yy-H/2)/f,np.ones_like(xx)],-1)
ids=[i for i in range(2,52,2) if P[i]['role']=='train'];sift=cv2.SIFT_create(nfeatures=3200,contrastThreshold=.015);kps=[];desc=[];cams=[];ims=[]
for i in ids:
 q=P[i];assert q['role']=='train';p=C[min(i+3,len(C)-1)]-C[max(i-3,0)];p[1]=0;p/=np.linalg.norm(p);z=.1*p+np.array([-1.,.04,0.]);z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 l=rays@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{q["id"]}-rgb.webp'))).convert('RGB'));hh,ww=im.shape[:2];u=(theta/(2*np.pi)+.5);v=.5-e/np.pi;x=(u*ww-.5).astype(np.float32);y=np.clip(v*hh-.5,0,hh-1).astype(np.float32);pic=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 sem=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{q["id"]}-labels.png'))));lh,lw=sem.shape;labels=sem[np.clip((v*lh).astype(int),0,lh-1),np.minimum((u%1*lw).astype(int),lw-1)];mask=np.uint8(np.isin(labels,(0,1))*255);mask=cv2.erode(mask,np.ones((3,3),np.uint8));mask[:int(H*.30)]=0;mask[int(H*.68):]=0
 kp,de=sift.detectAndCompute(cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY),mask);kps.append(np.asarray([p.pt for p in kp],float));desc.append(de);cams.append((C[i],A));ims.append(pic);print('row',i,'features',len(kp),flush=True)
# Pair ray intersection + angular triangulation consistency and union-find
parent={}
def root(a):
 if a not in parent:parent[a]=a
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
def union(a,b):
 x=root(a);y=root(b)
 if x!=y:parent[y]=x
def ray(a,k):
 p,A=cams[a];u=kps[a][k];d=np.r_[(u-np.array([W/2,H/2]))/f,1.]@A;return p,d/np.linalg.norm(d)
def check(i,k,j,l):
 a,d=ray(i,k);b,e=ray(j,l);q=np.array([d,-e]).T;v=np.linalg.lstsq(q,b-a,rcond=None)[0];p0=a+d*v[0];p1=b+e*v[1];m=(p0+p1)/2;gap=np.linalg.norm(p0-p1);dist=min(v)
 return dist>12 and max(v)<180 and gap<max(.18,dist*.0035) and np.linalg.norm(d-e)>.04
matcher=cv2.BFMatcher()
for i in range(len(ids)):
 for j in range(i+1,min(i+5,len(ids))):
  if st[ids[j]]-st[ids[i]]>45 or desc[i] is None or desc[j] is None or len(desc[i])<2 or len(desc[j])<2:continue
  a=matcher.knnMatch(desc[i],desc[j],k=2);b=matcher.knnMatch(desc[j],desc[i],k=2);back={m.queryIdx:m.trainIdx for v in b if len(v)==2 for m,n in [v] if m.distance<.75*n.distance};n=0
  for pair in a:
   if len(pair)!=2:continue
   m,k=pair
   if m.distance<.75*k.distance and back.get(m.trainIdx)==m.queryIdx and check(i,m.queryIdx,j,m.trainIdx):union((i,m.queryIdx),(j,m.trainIdx));n+=1
  print('pair',ids[i],ids[j],n,flush=True)
groups={}
for key in parent:groups.setdefault(root(key),[]).append(key)
out=[];records=[]
for group in groups.values():
 if len(group)<3:continue
 views=set(i for i,k in group)
 if len(views)!=len(group) or len(views)<3:continue
 A=[];bb=[]
 for i,k in group:
  a,d=ray(i,k);N=np.eye(3)-np.outer(d,d);A.append(N);bb.append(N@a)
 p=np.linalg.lstsq(np.concatenate(A),np.concatenate(bb),rcond=None)[0]
 def residual(p):
  rr=[]
  for i,k in group:
   a,A=cams[i];q=A@(p-a);rr.extend(np.array([W/2,H/2])+f*q[:2]/max(.01,q[2])-kps[i][k])
  return np.asarray(rr)
 r=least_squares(residual,p,loss='soft_l1',f_scale=1.5,max_nfev=12);err=np.linalg.norm(residual(r.x).reshape(-1,2),axis=1)
 if np.median(err)>1.8 or max(err)>4.5:continue
 if r.x[1]<-12 or r.x[1]>6:continue
 ds=[np.linalg.norm(r.x-cams[i][0]) for i,k in group]
 if min(ds)<12 or max(ds)>180:continue
 out.append(r.x);records.append(dict(world=r.x.tolist(),points=[[ids[i],*kps[i][k].tolist()]for i,k in group],medianPx=float(np.median(err)),maxPx=float(max(err))))
np.savez_compressed(R/'original-corridor-west-lower-ground-points-private.npz',world=np.asarray(out),views=np.asarray([len(q['points'])for q in records]),medianPx=np.asarray([q['medianPx']for q in records]))
(R/'original-corridor-west-lower-ground-tracks-private.json').write_text(json.dumps(records,separators=(',',':')));(R/'original-corridor-west-lower-ground-cameras-private.json').write_text(json.dumps([dict(row=i,cameraLocalM=cams[j][0].tolist(),cameraFrame=cams[j][1].tolist(),focalPx=f,resolution=[W,H])for j,i in enumerate(ids)]))
print('QUALIFIED TRACKS',len(out),'median residual',np.median([q['medianPx']for q in records]) if records else None,flush=True)
if out:
 a=np.asarray(out);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);p=a@B.T;mn=p[:,:2].min(0);mx=p[:,:2].max(0);uv=(p[:,:2]-mn)/(mx-mn)*np.array([900,500])+20;img=Image.new('RGB',(960,550),'#161823');dr=ImageDraw.Draw(img)
 for xy,z in zip(uv,p[:,2]):
  color=(int(np.clip(z*4,25,255)),180,240-int(np.clip(z*3,0,220)));dr.ellipse((xy[0]-2,xy[1]-2,xy[0]+2,xy[1]+2),fill=color)
 img.save(R/'original-corridor-west-lower-ground-review-private.jpg',quality=95)
