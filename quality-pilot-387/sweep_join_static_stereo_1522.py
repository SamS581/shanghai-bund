"""Training-only spherical plane sweep at the new Bund join. Candidate
depths require two photometrically agreeing source cameras and independent
reverse-depth support. No learned semantic masks for new cameras; not a
finished static reconstruction."""
import cv2,numpy as np,json,time,sys
from pathlib import Path
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'west-join-depth-1522';d.mkdir(exist_ok=True)
cam=json.load(open(p/'west-join-feature-refine-1513/camera-list-1513-private.json'))
z=np.load(p/'west-join-tracks-1516/join-tracks-1516-private.npz');C,R=z['C'],z['R']
files={f.stem:f for folder in(p/'original-panoramas-1497',p/'original-panoramas-1504')for f in folder.glob('*.jpg')}
W,H=768,384;cv2.setNumThreads(3);DEP=np.geomspace(3.,190.,88).astype('f4');im=[];g=[];masks=[];labs=[]
for q in cam:
 id=q['id'];f=Path('native-route-train')/(id+'.jpg')if q['old']else files[id];a=cv2.imread(str(f),cv2.IMREAD_REDUCED_COLOR_4);assert a is not None;a=cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA);im.append(a);idx=len(im)-1;mp=p/'west-join-masks-1519'/f'camera-{idx:02d}-static.png';mask=cv2.imread(str(mp),0);assert mask is not None;mask=cv2.resize(mask,(W,H),interpolation=cv2.INTER_NEAREST)>0;masks.append(mask);lab=cv2.imread(str(p/'west-join-masks-1519'/f'camera-{idx:02d}-labels.png'),0);labs.append(cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST));gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f4')/255.;g.append(gray)
theta=(np.arange(W,dtype='f4')+.5)/W*2*np.pi;e=(.5-(np.arange(H,dtype='f4')+.5)/H)*np.pi;th,el=np.meshgrid(theta,e);rays=np.stack([np.sin(th)*np.cos(el),np.sin(el),-np.cos(th)*np.cos(el)],-1).astype('f4')
coarse=np.load(p/'west-join-depth-1517/sweep-cross-supported-private.npz')['depth'];priors=[cv2.resize(q,(W,H),interpolation=cv2.INTER_NEAREST) for q in coarse]
colors=[q.astype('f4')/255. for q in im]
grads=[cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3)*.125 for a in g]
cv2.setUseOptimized(True)
def project(P,j):
 q=(P-C[j].astype('f4'))@R[j].astype('f4');length=np.linalg.norm(q,axis=-1);x=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(q[...,1]/np.maximum(length,1e-6),-1,1))/np.pi)*H-.5
 return x.astype('f4'),y.astype('f4'),length
def neighbor(i):
 dist=np.linalg.norm(C-C[i],axis=1)
 idx=[int(j)for j in np.argsort(dist) if 2<dist[j]<12]
 return idx[:3]
n=len(cam);maps=[];scores=[];support=[];start=time.time()
for i in range(n):
 N=neighbor(i);assert len(N)>=2
 world=rays@R[i].astype('f4').T;cv0=g[i];cost=np.empty((len(DEP),H,W),np.float32)
 for k,depth in enumerate(DEP):
  P=C[i].astype('f4')+world*depth;cs=[]
  for j in N:
   x,y,_=project(P,j);col=cv2.remap(g[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);gx=cv2.remap(grads[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);valid=cv2.remap(masks[j].astype('u1'),x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0;valid &= masks[i];rgb=cv2.remap(colors[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);delta=.70*np.minimum(abs(col-cv0),.30)+.40*np.minimum(abs(gx-grads[i]),.16)+.30*np.minimum(abs(rgb-colors[i]).mean(-1),.30);v0=valid.astype('f4');count=cv2.boxFilter(v0,-1,(5,5),normalize=True,borderType=cv2.BORDER_REFLECT);cost0=cv2.boxFilter(delta*v0,-1,(5,5),normalize=True,borderType=cv2.BORDER_REFLECT)/np.maximum(count,.01);cs.append(np.where((count>.60)&valid,cost0,.7))
  a=np.stack(cs);a.sort(axis=0);prior=priors[i];penalty=np.where(prior>0,.006*np.minimum(abs(np.log(depth/np.maximum(prior,.01))),2.),0.);cost[k]=(a[0]+a[1])*.5+penalty
 best=cost.argmin(axis=0);val=np.take_along_axis(cost,best[None],0)[0];others=cost.copy()
 for shift in [-2,-1,0,1,2]:np.put_along_axis(others,np.clip(best+shift,0,len(DEP)-1)[None],np.inf,axis=0)
 margin=others.min(0)-val;texture=cv2.boxFilter(abs(grads[i]),-1,(5,5));good=masks[i]&(val<.10)&(margin>.006)&(texture>.004)&(best>0)&(best<len(DEP)-1)&(el>-.65)&(el<.60)
 D=np.where(good,DEP[best],0).astype('f4');maps.append(D);scores.append(val);print('sweep',i,cam[i]['old'],int(good.sum()),round(time.time()-start,1),flush=True)
 np.savez_compressed(d/f'camera-{i:02d}-raw-private.npz',depth=D,cost=val,confidenceMargin=margin)
np.savez_compressed(d/'sweep-raw-private.npz',depth=np.array(maps),C=C,R=R)
rows=[];final=[]
for i,D in enumerate(maps):
 P=C[i].astype('f4')+(rays@R[i].astype('f4').T)*D[...,None];agree=np.zeros_like(D,'u1')
 for j in neighbor(i):
  x,y,target=project(P,j);other=cv2.remap(maps[j],x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);agree+=((D>0)&(other>0)&(abs(other-target)<np.maximum(.45,.065*target))).astype('u1')
 ok=(D>0)&(agree>=2);F=np.where(ok,D,0);final.append(F);rows.append({'old':cam[i]['old'],'raw':int((D>0).sum()),'crossSupported':int(ok.sum()),'near20m':int((ok&(D<20)).sum())});print('cross',i,rows[-1],flush=True)
np.savez_compressed(d/'sweep-cross-supported-private.npz',depth=np.array(final),C=C,R=R)
rep={'resolution':[W,H],'depthHypotheses':len(DEP),'trainCameras':n,'newTrainingCameras':sum(not q['old']for q in cam),'rawCandidates':sum(q['raw']for q in rows),'crossSupported':sum(q['crossSupported']for q in rows),'newCrossSupported':sum(q['crossSupported']for q in rows if not q['old']),'near20m':sum(q['near20m']for q in rows),'views':rows,'limits':'Higher resolution local-research semantic static masks in both reference and neighbor images, plus RGB/gradient/gray cost, weak coarse support prior and two independent reverse depth agreements. Night semantic classes and moving/glass surfaces may still be imperfect; no holdout appearance or walkable geometry yet.'}
(d/'sweep-1522-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

