"""Training-only spherical plane sweep at the new Bund join. Candidate
depths require two photometrically agreeing source cameras and independent
reverse-depth support. No learned semantic masks for new cameras; not a
finished static reconstruction."""
import cv2,numpy as np,json,time,sys
from pathlib import Path
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'west-join-depth-1517';d.mkdir(exist_ok=True)
cam=json.load(open(p/'west-join-feature-refine-1513/camera-list-1513-private.json'))
z=np.load(p/'west-join-tracks-1516/join-tracks-1516-private.npz');C,R=z['C'],z['R']
files={f.stem:f for folder in(p/'original-panoramas-1497',p/'original-panoramas-1504')for f in folder.glob('*.jpg')}
W,H=384,192;cv2.setNumThreads(2);DEP=np.geomspace(3.,190.,66).astype('f4');im=[];g=[]
for q in cam:
 id=q['id'];f=Path('native-route-train')/(id+'.jpg')if q['old']else files[id];a=cv2.imread(str(f),cv2.IMREAD_REDUCED_COLOR_4);assert a is not None;a=cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA);im.append(a);gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f4')/255.;g.append(gray)
theta=(np.arange(W,dtype='f4')+.5)/W*2*np.pi;e=(.5-(np.arange(H,dtype='f4')+.5)/H)*np.pi;th,el=np.meshgrid(theta,e);rays=np.stack([np.sin(th)*np.cos(el),np.sin(el),-np.cos(th)*np.cos(el)],-1).astype('f4')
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
   x,y,_=project(P,j);col=cv2.remap(g[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);gx=cv2.remap(grads[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);delta=np.minimum(abs(col-cv0),.30)+.7*np.minimum(abs(gx-grads[i]),.16);cs.append(cv2.boxFilter(delta,-1,(5,5),normalize=True,borderType=cv2.BORDER_REFLECT))
  a=np.stack(cs);a.sort(axis=0);cost[k]=(a[0]+a[1])*.5
 best=cost.argmin(axis=0);val=np.take_along_axis(cost,best[None],0)[0];others=cost.copy()
 for shift in [-2,-1,0,1,2]:np.put_along_axis(others,np.clip(best+shift,0,len(DEP)-1)[None],np.inf,axis=0)
 margin=others.min(0)-val;texture=cv2.boxFilter(abs(grads[i]),-1,(5,5));good=(val<.11)&(margin>.008)&(texture>.006)&(best>0)&(best<len(DEP)-1)&(el>-.65)&(el<.60)
 D=np.where(good,DEP[best],0).astype('f4');maps.append(D);scores.append(val);print('sweep',i,cam[i]['old'],int(good.sum()),round(time.time()-start,1),flush=True)
 np.savez_compressed(d/f'camera-{i:02d}-raw-private.npz',depth=D,cost=val,confidenceMargin=margin)
np.savez_compressed(d/'sweep-raw-private.npz',depth=np.array(maps),C=C,R=R)
rows=[];final=[]
for i,D in enumerate(maps):
 P=C[i].astype('f4')+(rays@R[i].astype('f4').T)*D[...,None];agree=np.zeros_like(D,'u1')
 for j in neighbor(i):
  x,y,target=project(P,j);other=cv2.remap(maps[j],x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);agree+=((D>0)&(other>0)&(abs(other-target)<np.maximum(.65,.09*target))).astype('u1')
 ok=(D>0)&(agree>=2);F=np.where(ok,D,0);final.append(F);rows.append({'old':cam[i]['old'],'raw':int((D>0).sum()),'crossSupported':int(ok.sum()),'near20m':int((ok&(D<20)).sum())});print('cross',i,rows[-1],flush=True)
np.savez_compressed(d/'sweep-cross-supported-private.npz',depth=np.array(final),C=C,R=R)
rep={'resolution':[W,H],'depthHypotheses':len(DEP),'trainCameras':n,'newTrainingCameras':sum(not q['old']for q in cam),'rawCandidates':sum(q['raw']for q in rows),'crossSupported':sum(q['crossSupported']for q in rows),'newCrossSupported':sum(q['crossSupported']for q in rows if not q['old']),'near20m':sum(q['near20m']for q in rows),'views':rows,'limits':'Photometric training-only cross-depth agreement among at least two neighbors. Downsampled. Moving object and glass contamination possible; no holdout appearance and no navigable reconstruction yet.'}
(d/'sweep-1517-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
