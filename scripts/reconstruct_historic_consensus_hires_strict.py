"""Training-only world registered façade color and relief. Fitted frontage
planes are approximate, texture samples use calibrated 7680 panoramas and
building semantics plus nearest stereo checks. No held-out colors used to
make assets. Unobserved cells transparent; no inferred skyline silhouette."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
cv2.setNumThreads(1)
root=Path('historic-consensus-hires-strict');root.mkdir(exist_ok=True)
front=json.load(open('historic-daynight/historic-facade-manifest.json'))['rows'];pose=json.load(open('capture/poses.json'))['poses'];A=np.load('historic-static-cloud.npy');A=A[(A[:,5]==2)&(A[:,7]>=1),:];G=[];K=5;stride=.09
for q in front:
 c=np.array(q['frontXZ']);t=np.array(q['tangentXZ']);n=np.array(q['eastNormalXZ']);W=int(np.ceil(q['widthM']/stride));H=int(np.ceil(q['modeledFacadeHeightM']/stride));u=((np.arange(W)+.5)/W-.5)*q['widthM'];y=q['baseY']+(H-np.arange(H)-.5)/H*q['modeledFacadeHeightM'];U,Y=np.meshgrid(u,y);delta=A[:,[0,2]]-c;au=delta@t;ad=delta@n
 k=(abs(au)<q['widthM']*.51)&(A[:,1]>=y.min()-.5)&(A[:,1]<=y.max()+.5)&(abs(ad)<2.5)
 pts=np.column_stack([au[k],A[k,1]]);dep=ad[k];tree=cKDTree(pts);dist,idx=tree.query(np.column_stack([U.ravel(),Y.ravel()]),k=min(8,len(pts)),workers=3)
 if idx.ndim==1:continue
 d0=dist[:,0].reshape(H,W);local=dep[idx];val=np.median(local,axis=1).reshape(H,W);relief=np.where(d0<1.25,np.clip(val,-1.8,1.8),0);relief=gaussian_filter(relief,1.8)
 # A 2D neighborhood must contain actual training stereo; only small gaps
 # within 2.0m are considered, and require a stronger three-photo consensus.
 P=np.stack([c[0]+U*t[0]+relief*n[0],Y,c[1]+U*t[1]+relief*n[1]],-1).astype(np.float32)
 G.append({'q':q,'P':P,'d0':d0,'relief':relief.astype(np.float32),'score':np.full((H,W,K),np.inf,np.float32),'rgb':np.zeros((H,W,K,3),np.uint8),'votes':np.zeros((H,W),np.uint16),'depthVotes':np.zeros((H,W),np.uint16),'skyVotes':np.zeros((H,W),np.uint16)})
 print('front',q['id'],W,H,'support',int((d0<1.25).sum()),flush=True)
def sample(g,pose,im,lab,depthmap=None):
 P=g['P'];C=np.array(pose['cameraLocalM']);R=np.array(pose['rotationCameraToWorld']);v=P-C;d=np.linalg.norm(v,axis=-1);ray=v@R
 az=np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi);el=np.arcsin(np.clip(ray[...,1]/d,-1,1))
 h,w=lab.shape;uu=np.int32(az*w/(2*np.pi))%w;vv=np.clip(np.int32((.5-el/np.pi)*h),0,h-1)
 sem=lab[vv,uu];valid=(sem==2)&(d>8)&(d<125)&(v[...,0]<-10)&(g['d0']<2.)
 # Reject rays with a supported foreground obstruction. Unknown rays must
 # eventually be corroborated by stronger independent color agreement.
 measured=np.zeros_like(d,dtype=bool)
 if depthmap is not None:
  dh,dw=depthmap.shape;u2=np.int32(az*dw/(2*np.pi))%dw;v2=np.clip(np.int32((.5-el/np.pi)*dh),0,dh-1);z=depthmap[v2,u2]
  measured=(z>0)&(abs(z-d)<np.maximum(2.,d*.05));valid&=~((z>0)&(abs(z-d)>np.maximum(3.,d*.07)))
 h,w=im.shape[:2];u3=np.int32(az*w/(2*np.pi))%w;v3=np.clip(np.int32((.5-el/np.pi)*h),0,h-1);rgb=im[v3,u3]
 return rgb,valid,measured,d,(sem==10)&(d>8)&(d<125)&(v[...,0]<-10)
for i,q in enumerate(p for p in pose if p['role']=='train'):
 nearby=[g for g in G if abs(g['q']['frontXZ'][1]-q['cameraLocalM'][2])<108]
 if not nearby:continue
 im=np.asarray(Image.open('full-originals/'+q['id']+'.jpg').convert('RGB'));label=np.asarray(Image.open('capture/train/'+q['id']+'-labels.png'));# erode building mask so source sky/trees cannot contaminate
 safe=cv2.erode(np.uint8(label==2),np.ones((3,3),np.uint8));lab=np.where(safe,2,np.where(label==10,10,0))
 d=np.load('capture/depth/'+q['id']+'.npz');h,w=d['shape'];dd=np.zeros((h,w),np.float32);dd.ravel()[d['index']]=d['depth'];# use nearby sparse depth only, do not inpaint
 for g in nearby:
  rgb,valid,measured,dist,sky=sample(g,q,im,lab,dd);g['skyVotes']+=sky;idx=np.argmax(g['score'],axis=-1);yy,xx=np.indices(idx.shape);score=dist+np.where(measured,0,28);ok=valid&(score<g['score'][yy,xx,idx]);g['score'][yy[ok],xx[ok],idx[ok]]=score[ok];g['rgb'][yy[ok],xx[ok],idx[ok]]=rgb[ok];g['votes']+=valid;g['depthVotes']+=valid&measured
 if i%20==0:print('train',i,flush=True)
rows=[]
for g in G:
 q=g['q'];colors=g['rgb'];valid=np.isfinite(g['score']);med=np.ma.median(np.ma.array(colors.astype(np.float32),mask=np.broadcast_to(~valid[...,None],colors.shape)),axis=2).filled(0);dev=np.abs(colors-med[:,:,None,:]).mean(-1);cons=(valid&(dev<24)).sum(-1);observed=(g['d0']<1.25)&(g['depthVotes']>=1)&(cons>=2);inferred=(~observed)&(g['d0']<1.75)&(cons>=3)&(g['votes']>=3);skyReject=(g['skyVotes']>=3)&(g['skyVotes']>=.42*(g['skyVotes']+g['votes']));observed&=~skyReject;inferred&=~skyReject;ok=observed|inferred
 if ok.sum()<200:continue
 H,W=ok.shape;name='facade-consensus-'+q['id'];tex=Image.fromarray(np.dstack([np.uint8(np.clip(med,0,255)),np.uint8(ok)*255]),'RGBA');tex.save(root/(name+'.webp'),quality=94,method=2)
 # Compact rectilinear actual depth mesh, half-cell boundary values, UV
 # sampled at native grid centers; only supported texture fragments display.
 P=g['P'];step=8;ri=np.unique(np.r_[0,np.arange(0,H,step),H-1]);ci=np.unique(np.r_[0,np.arange(0,W,step),W-1]);vv,uu=np.meshgrid(ri,ci,indexing='ij');geo=P[vv,uu];uv=np.stack([(uu+.5)/W,1-(vv+.5)/H],-1).astype(np.float32);I=[];nc=len(ci)
 for j in range(len(ri)-1):
  for k in range(nc-1):
   a0=j*nc+k;I.extend([a0,a0+nc,a0+1,a0+1,a0+nc,a0+nc+1])
 idx=np.array(I,'<u4');pos=geo.astype('<f4');uv=uv.astype('<f4');import struct
 with open(root/(name+'.bin'),'wb') as f:f.write(struct.pack('<II',pos.size//3,len(idx)));pos.tofile(f);uv.tofile(f);idx.tofile(f)
 g.update(med=med,ok=ok,nearest=colors[np.indices(ok.shape)[0],np.indices(ok.shape)[1],np.argmin(g['score'],axis=-1)])
 row={'id':q['id'],'texture':name+'.webp','mesh':name+'.bin','frontXZ':q['frontXZ'],'width':W,'height':H,'triangles':len(idx)//3,'skyRejectedCells':int(skyReject.sum()),'observedCells':int(observed.sum()),'inferredCells':int(inferred.sum()),'observedM2':float(observed.sum()*q['widthM']*q['modeledFacadeHeightM']/(W*H)),'inferredM2':float(inferred.sum()*q['widthM']*q['modeledFacadeHeightM']/(W*H))}
 rows.append(row);print(row,flush=True)
# Frozen holdouts compare consensus against nearest training texture on shared
# static facade rays, no role leakage.
scores=[]
for q in [p for p in pose if p['role']=='holdout']:
 im=np.asarray(Image.open('full-originals/'+q['id']+'.jpg').convert('RGB'));label=np.asarray(Image.open('capture/holdout/'+q['id']+'-labels.png'))
 for g in G:
  if 'ok' not in g or abs(g['q']['frontXZ'][1]-q['cameraLocalM'][2])>105:continue
  rgb,v,_,d,_=sample(g,q,im,label);common=v&g['ok'];
  if common.sum()<80:continue
  scores.append({'photoId':q['id'],'facade':g['q']['id'],'cells':int(common.sum()),'nearestMAE':float(abs(rgb.astype(float)-g['nearest'])[common].mean()/255),'consensusMAE':float(abs(rgb.astype(float)-g['med'])[common].mean()/255)})
m={'source':'Mapillary original training panoramas, fitted historic footprint front lines and training stereo, CC BY-SA4.0, OSM ODbL','rows':rows,'default':False,'limits':'World-space bounded relief/color from observed training stereo and semantic multiview consensus. Inferred cells have three agreeing colors near stereo, not surveyed geometry. Dusk only. Unknown transparent.','holdout':scores};json.dump(m,open(root/'manifest.json','w'),indent=2)
print('total',len(rows),sum(r['observedM2'] for r in rows),sum(r['inferredM2'] for r in rows),'heldout',len(scores),np.mean([x['nearestMAE'] for x in scores]),np.mean([x['consensusMAE'] for x in scores]),flush=True)
