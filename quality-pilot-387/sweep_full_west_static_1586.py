"""Expanded west spherical plane-sweep, static near/mid geometry
beyond pavement. Training-only calibrated panorama views, moving
objects/sky/unknown/ground excluded. Reverse depth agreement >=2.
Raw per-reference checkpoints saved; incomplete tiles not selection."""
import cv2,numpy as np,json,time
from pathlib import Path
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-static-stereo-1586';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam0=json.load(open(S/'camera-list-1559-private.json'));z=np.load(S/'west-full-corrected-1559-private.npz');idx=np.arange(0,len(cam0),2);cam=[cam0[i]for i in idx];C=z['C'][idx].astype('f4');R=z['R'][idx].astype('f4');files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};W,H=640,320;DEP=np.geomspace(2.8,120,60).astype('f4');cv2.setNumThreads(2);cv2.setUseOptimized(True);colors=[];g=[];grad=[];masks=[];labs=[]
for i,q in zip(idx,cam):
 im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_4);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);l=cv2.resize(l,(W,H),interpolation=cv2.INTER_NEAREST);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_NEAREST)>0;mask=m&(l>=2)&(l<=9);gr=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4')/255.;colors.append(im.astype('f4')/255.);g.append(gr);grad.append(cv2.Sobel(gr,cv2.CV_32F,1,0,ksize=3)*.125);masks.append(mask);labs.append(l)
theta=(np.arange(W,dtype='f4')+.5)/W*2*np.pi;el=(.5-(np.arange(H,dtype='f4')+.5)/H)*np.pi;th,e=np.meshgrid(theta,el);ray=np.stack([np.sin(th)*np.cos(e),np.sin(e),-np.cos(th)*np.cos(e)],-1).astype('f4')
def proj(P0,i):
 q=(P0-C[i])@R[i];d=np.linalg.norm(q,axis=-1);u=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-7),-1,1))/np.pi)*H-.5).astype('f4');return u,v,d
def nbr(i):
 d=np.linalg.norm(C-C[i],axis=1);ids=[int(j)for j in np.argsort(d)if 3.0<d[j]<27.]
 return ids[:4]
raw=[];total=len(cam);begin=time.time()
for i in range(total):
 f=D/f'raw-{i:02d}-private.npz'
 if f.exists():
  x=np.load(f)['depth'];raw.append(x);print('reuse raw',i,int((x>0).sum()),flush=True);continue
 N=nbr(i);assert len(N)>=2
 world=ray@R[i].T;V=np.full((len(DEP),H,W),.7,'f4')
 for k,h in enumerate(DEP):
  q=C[i]+world*h;val=[];valid0=masks[i]&(q[...,1]>-4.8)&(q[...,1]<65)&(e>-.65)&(e<.60)
  if not valid0.any():continue
  for j in N:
   x,y,_=proj(q,j);g0=cv2.remap(g[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);g1=cv2.remap(grad[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cl=cv2.remap(colors[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);m=cv2.remap(masks[j].astype('u1'),x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0;good=valid0&m;dif=.6*np.minimum(abs(g0-g[i]),.3)+.4*np.minimum(abs(g1-grad[i]),.18)+.35*np.minimum(abs(cl-colors[i]).mean(-1),.30);wt=cv2.boxFilter(good.astype('f4'),-1,(5,5));ss=cv2.boxFilter(dif*good,-1,(5,5))/np.maximum(wt,.01);val.append(np.where(good&(wt>.55),ss,.7))
  a=np.sort(np.stack(val),axis=0);V[k]=.5*(a[0]+a[1])
 best=V.argmin(0);cost=np.take_along_axis(V,best[None],0)[0]
 for d in [-2,-1,0,1,2]:np.put_along_axis(V,np.clip(best+d,0,len(DEP)-1)[None],np.inf,axis=0)
 margin=V.min(0)-cost;tex=cv2.boxFilter(abs(grad[i]),-1,(5,5));ok=masks[i]&(cost<.12)&(margin>.009)&(tex>.005)&(best>0)&(best<len(DEP)-1);d=np.where(ok,DEP[best],0).astype('f4');raw.append(d);np.savez_compressed(f,depth=d,cost=cost,margin=margin);print('raw',i,'/',total,int(ok.sum()),round(time.time()-begin,1),flush=True)
maps=np.array(raw);final=[];pts=[];cols=[];ids=[];lab0=[];rows=[]
for i,ds in enumerate(maps):
 P0=C[i]+(ray@R[i].T)*ds[...,None];v0=np.zeros(ds.shape,'u1')
 for j in nbr(i):
  x,y,d=proj(P0,j);dd=cv2.remap(maps[j],x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);v0+=((dd>0)&(ds>0)&(abs(dd-d)<np.maximum(.65,.065*d))).astype('u1')
 ok=(ds>0)&(v0>=2);final.append(np.where(ok,ds,0));pts.append(P0[ok]);cols.append(colors[i][ok][:,::-1]);ids.append(np.full(ok.sum(),i,'i2'));lab0.append(labs[i][ok]);rows.append({'referenceIndex':int(i),'rawCandidates':int((ds>0).sum()),'crossSupported':int(ok.sum()),'near20m':int((ok&(ds<20)).sum())});print(rows[-1],flush=True)
xyz=np.concatenate(pts);rgb=np.concatenate(cols);lab=np.concatenate(lab0);ref=np.concatenate(ids);np.savez_compressed(D/'west-stereo-1586-private.npz',xyz=xyz,rgb=rgb,label=lab,reference=ref,depth=np.array(final),C=C,R=R,sourceIndex=idx)
rep={'trainReferenceCameras':len(cam),'resolution':[W,H],'hypotheses':len(DEP),'rawCandidates':int(sum(q['rawCandidates']for q in rows)),'crossSupported':len(xyz),'near20m':int(sum(q['near20m']for q in rows)),'rows':rows,'limits':'Expanded source candidate 3D depth from train images, reverse support from >=2 independent reference maps. Semantic masks and geometry uncertain, no heldout visual comparison; not actual surface completion or walkability.'};(D/'west-stereo-1586-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
