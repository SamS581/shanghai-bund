"""Constrained multiview photographic skyline depth plane sweep.
All inputs are frozen training panoramas. Global east-facing pinhole crops
share world orientation. Search absolute east depth using robust normalized
local contrast across six widely separated actual cameras. Output uncertainty
and training-only confidence; no heldout tuning or invented pixels."""
import json,sys,time,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
p=Path('quality-pilot-387/skyline-sweep-502');anchorTarget=float(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
views=json.load(open(p/'views-private.json'));anchor=min(views,key=lambda q:abs(q['z']-anchorTarget));refTargets=[float(z) for z in sys.argv[3:]];refs=[min(views,key=lambda q:abs(q['z']-z)) for z in refTargets];assert len(refs)>=6 and len({q['id'] for q in refs})==len(refs) and all(q['id']!=anchor['id'] for q in refs)
H,W=anchor['shape'];f=anchor['f'];cy=anchor['cy'];cx=W/2;C=np.asarray(anchor['C']);Y,X=np.mgrid[:H,:W].astype('f4');xs=(X+.5-cx)/f;ys=-(Y+.5-cy)/f
# Native photos resampled at calibrated common world-facing orientation.
def input(q):
 rgb=np.asarray(Image.open(p/(q['id']+'.jpg')).convert('RGB'));L=np.asarray(Image.open(p/(q['id']+'-label.png')))
 gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f4')/255
 mean=cv2.GaussianBlur(gray,(0,0),3.);sd=np.sqrt(np.maximum(cv2.GaussianBlur(gray**2,(0,0),3.)-mean**2,0)+.0015)
 norm=np.clip((gray-mean)/sd,-3,3)
 return rgb,L,np.stack([gray,norm],-1)
A,L,feat=input(anchor);refdata=[]
for q in refs:
 rgb,label,feature=input(q);refdata.append((np.asarray(q['C']),feature,label))
# A conservative native photo alpha: coarse labels plus color-assisted edges.
coarse=np.isin(L,[2,3,4,5,6,7,8,9])&(Y<cy+7)&(X<930)
k=np.ones((9,9),np.uint8);sure=cv2.erode(coarse.astype('u1'),np.ones((5,5),'u1'))>0;band=cv2.dilate(coarse.astype('u1'),k)>0
mask=np.zeros((H,W),'u1');mask[band]=cv2.GC_PR_BGD;mask[coarse]=cv2.GC_PR_FGD;mask[sure]=cv2.GC_FGD;mask[(Y>cy+7)|(X>=930)]=cv2.GC_BGD
bg=np.zeros((1,65),np.float64);fg=bg.copy()
cv2.grabCut(A,mask,None,bg,fg,3,cv2.GC_INIT_WITH_MASK);photo=(mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)
# High-confidence foreground prior only. Use broader silhouette in cost filters.
roi=cv2.dilate(photo.astype('u1'),np.ones((7,7),'u1'))>0
r0,r1=max(0,np.where(roi)[0].min()-4),min(H,np.where(roi)[0].max()+5)
y0=y0a=ys[r0:r1];x0=xs[r0:r1];A0=feat[r0:r1];h=r1-r0
# Sweep x-coordinate rather than radial distance. Uniform inverse baseline.
depths=1/np.linspace(1/1850,1/385,108)
costs=np.empty((len(depths),h,W),np.float16);support=np.empty((len(depths),h,W),np.uint8)
t=time.time()
for i,D in enumerate(depths):
 d=D-C[0];stack=[];ok=[]
 for Cj,B,Lj in refdata:
  dj=D-Cj[0];u=f*((C[2]-Cj[2]+d*x0)/dj)+cx-.5;v=cy-.5-f*((C[1]-Cj[1]+d*y0)/dj)
  B1=cv2.remap(B,u.astype('f4'),v.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  label=cv2.remap(Lj,u.astype('f4'),v.astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
  valid=(u>=2)&(u<W-3)&(v>=2)&(v<H-3)&np.isin(label,[2,3,4,5,6,7,8,9])
  # Normalized local contrast is resistant to changing dusk exposure.
  delta=.72*np.minimum(np.abs(A0[...,1]-B1[...,1]),2.1)+.28*np.minimum(np.abs(A0[...,0]-B1[...,0])*3.,2.1)
  delta=cv2.boxFilter(delta,-1,(5,5),normalize=True)
  stack.append(delta+np.where(valid,0.,.45).astype('f4'));ok.append(valid)
 ss=np.sort(np.stack(stack),axis=0);costs[i]=np.mean(ss[:4],axis=0);support[i]=np.sum(ok,axis=0)
 if i%25==0:print('plane',i,'worldX',D,'seconds',time.time()-t,flush=True)
idx=np.argmin(costs,axis=0);rr,cc=np.indices(idx.shape);best=costs[idx,rr,cc].astype('f4')
# confidence: compare second minimum >= 4 depth indices away
alt=np.full(idx.shape,np.inf,dtype='f4')
for i in range(len(depths)):alt=np.minimum(alt,np.where(np.abs(i-idx)>=4,costs[i],np.inf).astype('f4'))
gap=alt-best;sup=support[idx,rr,cc]
# Median-consistent and reverse-baseline supported best planes.
D=depths[idx].astype('f4');Dmed=cv2.medianBlur(D,5)
good=(best<.65)&(gap>.035)&(sup>=3)&(np.abs(D-Dmed)<np.maximum(50.,.09*Dmed))&photo[r0:r1]
gfull=np.zeros((H,W),bool);gfull[r0:r1]=good
Dfull=np.full((H,W),np.nan,np.float32);Dfull[r0:r1]=Dmed;Dfull[~gfull]=np.nan
assert gfull.sum()>1000,int(gfull.sum())
# Nearest supported fill only on measured photo surface; label as inferred.
dist,inds=distance_transform_edt(~gfull,return_indices=True);filled=Dfull[tuple(inds)];filled[~photo]=np.nan
# Small median suppresses isolated inconsistency without bridging large depth edges.
F=np.nan_to_num(filled,nan=900.).astype('f4');F=cv2.medianBlur(F,5);F[~photo]=np.nan
np.savez_compressed(out/'depth-private.npz',depthX=F,valid=gfull,alpha=photo,rawBest=np.pad(D,((r0,H-r1),(0,0)),constant_values=np.nan),distanceToSupport=dist.astype('f4'))
Image.fromarray(np.uint8(photo)*255).save(out/'alpha.png')
cm=cv2.applyColorMap(np.uint8(np.clip((F-385)/(1850-385),0,1)*255),cv2.COLORMAP_TURBO);cm[~photo]=0;Image.fromarray(cm[...,::-1]).save(out/'depth-view.png')
report={'trainingAnchorId':anchor['id'],'trainingAnchorZ':float(anchor['z']),'trainingReferences':[q['id'] for q in refs],'spherePanoramaPoseOnly':True,'planes':len(depths),'worldXRangeM':[float(depths.min()),float(depths.max())],'photoForegroundPixels':int(photo.sum()),'acceptedDepthPixels':int(gfull.sum()),'acceptedFraction':float(gfull.sum()/photo.sum()),'nearestFillPixels':int(photo.sum()-gfull.sum()),'supportedDepthXPercentiles':np.percentile(Dfull[gfull],[5,25,50,75,95]).tolist(),'medianBestNormalizedCost':float(np.median(best[good])),'medianAlternateGap':float(np.median(gap[good])),'limits':'Single anchor frontal surface; no unseen rear faces. Depth fill is explicitly inferred; use independent actual views and parallax tests before selection. Color never synthesized.'}
(out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
