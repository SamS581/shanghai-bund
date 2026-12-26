"""Targeted spherical stereo for the lower Signal Tower surroundings.
Restrict search volume to lower terrain, use semantic static labels,
reverse support across two independent reference depth maps. A failed
plane-grid attempt remains recorded separately. No appearance reserves."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import cv2,numpy as np,json,time
from pathlib import Path
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'signal-lower-stereo-1600';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam0=json.load(open(S/'camera-list-1559-private.json'));z=np.load(S/'west-full-corrected-1559-private.npz');idx=np.arange(38,70,2);cam=[cam0[i]for i in idx];C=z['C'][idx].astype('f4');R=z['R'][idx].astype('f4')
files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};W,H=960,480;DEP=np.geomspace(12,95,65).astype('f4');cv2.setNumThreads(2);colors=[];g=[];grad=[];labels=[]
for i,q in zip(idx,cam):
 im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_4);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);l=cv2.resize(l,(W,H),interpolation=cv2.INTER_NEAREST);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_NEAREST)>0;l=np.where(m&np.isin(l,[0,1,9]),np.where(l==9,9,0),255).astype('u1');gr=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4')/255.;colors.append(im.astype('f4')/255.);g.append(gr);grad.append(cv2.Sobel(gr,cv2.CV_32F,1,0,ksize=3)*.125);labels.append(l)
theta=(np.arange(W,dtype='f4')+.5)/W*2*np.pi;el=(.5-(np.arange(H,dtype='f4')+.5)/H)*np.pi;th,e=np.meshgrid(theta,el);ray=np.stack([np.sin(th)*np.cos(e),np.sin(e),-np.cos(th)*np.cos(e)],-1).astype('f4')
def proj(P0,i):
 q=(P0-C[i])@R[i];d=np.linalg.norm(q,axis=-1);u=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-7),-1,1))/np.pi)*H-.5).astype('f4');return u,v,d
def nbr(i):
 d=np.linalg.norm(C-C[i],axis=1);return [int(j)for j in np.argsort(d)if 5<d[j]<29.][:4]
def roi(q):
 return (q[...,0]>111)&(q[...,0]<190)&(q[...,2]>455)&(q[...,2]<550)&(q[...,1]>-6.8)&(q[...,1]<-1.7)
raw=[];t=time.time()
for i in range(len(cam)):
 f=D/f'raw-{i:02d}-private.npz'
 if f.exists():raw.append(np.load(f)['depth']);continue
 N=nbr(i);wi=ray@R[i].T;ok0=np.zeros((H,W),'bool')
 for h in DEP[::2]:ok0|=roi(C[i]+wi*h)
 ok0&=labels[i]<10
 if not ok0.any():raw.append(np.zeros((H,W),'f4'));continue
 # Crop to valid source rays, including an image seam if present.
 yy,xx=np.where(ok0);y0=max(0,yy.min()-3);y1=min(H,yy.max()+4);x0=max(0,xx.min()-3);x1=min(W,xx.max()+4);sl=np.s_[y0:y1,x0:x1];world=wi[sl];l=labels[i][sl];gg=g[i][sl];gr=grad[i][sl];col=colors[i][sl];VV=np.full((len(DEP),*l.shape),.7,'f4')
 for k,h in enumerate(DEP):
  q=C[i]+world*h;v0=roi(q)&(l<10)
  if not v0.any():continue
  costs=[]
  for j in N:
   u,v,_=proj(q,j);l2=cv2.remap(labels[j],u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);good=v0&(l2==l);r0=cv2.remap(g[j],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);r1=cv2.remap(grad[j],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);c2=cv2.remap(colors[j],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
   diff=.60*np.minimum(abs(r0-gg),.3)+.40*np.minimum(abs(r1-gr),.18)+.30*np.minimum(abs(c2-col).mean(-1),.3);w=cv2.boxFilter(good.astype('f4'),-1,(5,5));co=cv2.boxFilter(diff*good,-1,(5,5))/np.maximum(w,.01);costs.append(np.where(good&(w>.50),co,.7))
  a=np.sort(np.stack(costs),axis=0);VV[k]=.5*(a[0]+a[1])
 best=VV.argmin(0);cost=np.take_along_axis(VV,best[None],0)[0]
 for d in [-2,-1,0,1,2]:np.put_along_axis(VV,np.clip(best+d,0,len(DEP)-1)[None],np.inf,axis=0)
 margin=VV.min(0)-cost;tex=cv2.boxFilter(abs(gr),-1,(5,5));ok=(l<10)&(cost<.105)&(margin>.007)&(tex>.003)&(best>0)&(best<len(DEP)-1)
 dep=np.zeros((H,W),'f4');dep[sl]=np.where(ok,DEP[best],0);raw.append(dep);np.savez_compressed(f,depth=dep);print('raw',i,len(cam),int(ok.sum()),round(time.time()-t,1),flush=True)
maps=np.array(raw);pts=[];cols=[];ids=[];lab=[];rows=[]
for i,ds in enumerate(maps):
 P0=C[i]+(ray@R[i].T)*ds[...,None];v0=np.zeros(ds.shape,'u1')
 for j in nbr(i):
  x,y,d=proj(P0,j);dd=cv2.remap(maps[j],x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);v0+=((dd>0)&(ds>0)&(abs(dd-d)<np.maximum(.65,.035*d))).astype('u1')
 ok=(ds>0)&(v0>=2)&roi(P0);pts.append(P0[ok]);cols.append(colors[i][ok][:,::-1]);ids.append(np.full(ok.sum(),i,'i2'));lab.append(labels[i][ok]);rows.append({'referenceIndex':int(i),'rawCandidates':int((ds>0).sum()),'crossSupported':int(ok.sum())})
X=np.concatenate(pts);RGB=np.concatenate(cols);R0=np.concatenate(ids);L=np.concatenate(lab);G=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');dist=cKDTree(G['cameraPath']).query(X[:,[0,2]])[0];ok=dist>4.;X=X[ok];RGB=RGB[ok];R0=R0[ok];L=L[ok]
np.savez_compressed(D/'lower-stereo-private.npz',xyz=X,rgb=RGB,reference=R0,label=L,sourceIndex=idx)
rep={'trainingReferenceCameras':len(cam),'resolution':[W,H],'hypotheses':len(DEP),'rawCandidates':int(sum(q['rawCandidates']for q in rows)),'crossSupportedLower':len(X),'semanticCounts':{str(k):int((L==k).sum())for k in [0,9]},'rows':rows,'limits':'Targeted training stereo, not whole-photo reserve. Lower height and semantic surface candidates uncertain; no measured continuous path.'};(D/'lower-stereo-1600-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
