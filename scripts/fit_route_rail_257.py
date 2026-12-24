"""Fit a bounded correction to the prior river-edge path from multiple
calibrated training fence silhouettes. Whole-photo holdouts score only after
fitting. Semantic masks are approximate, so retain uncertainty and reject weak fits."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));ps=json.load(open('capture/poses.json'))['poses'];C=np.array([p['pose']['cameraLocalM'] for p in r['views']]);C=C[np.argsort(C[:,2])];lo,hi=C[0,2],C[-1,2]
def center(z):return np.interp(z,C[:,2],C[:,0])
def ground(x,z):
 a,b,c=r['ground']['planeYXZ'];y=a*x+b*z+c
 for band in r['ground'].get('planeBands',[]):
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];v=np.clip((z-l)/(h-l),0,1);w=v*v*(3-2*v);y=y*(1-w)+(a*x+b*z+c)*w
 return y
def edge1(z):
 for k,ok in [('railNorthExtension',lambda n:z<n[-1]['zM']),('railExtension',lambda n:z>12)]:
  ns=r.get(k,{}).get('nodes')
  if ns and ok(ns):return center(z)+max(3.5,np.interp(z,[q['zM'] for q in ns],[q['offsetM'] for q in ns]))
 n=r['rail']['xAtZMinus64']+r['rail']['dxDz']*(z+64);o=11.8+(z+63.9)*.045;v=np.clip((-z-58)/14,0,1);w=v*v*(3-2*v);return (1-w)*o+w*n
Z=np.arange(lo+.25,hi,.6);E=np.array([edge1(z) for z in Z]);bands=np.arange(lo,hi+20,20);bi=np.clip(np.digitize(Z,bands)-1,0,len(bands)-2);offsets=np.arange(-.65,.651,.10);heights=np.arange(.8,1.251,.075)
def evaluate(role):
 # For every candidate, accumulate projected semantic fence and upper-edge
 # evidence once per camera. Local field limited to visible near rail (<12m).
 rows=[]
 for p in ps:
  if p['role']!=role:continue
  c=np.array(p['cameraLocalM']);Q=np.array(p['rotationCameraToWorld']);lab=np.asarray(Image.open(Path('capture')/role/(p['id']+'-labels.png')));h,w=lab.shape;fence=(lab==4);fence=cv2.morphologyEx(fence.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0
  # True fence silhouette is lower confidence when adjacent labels are moving.
  dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),np.uint8))>0;upper=fence&~np.roll(fence,2,axis=0)&~dynamic
  dist=cv2.distanceTransform(np.uint8(~fence),cv2.DIST_L2,3);dt=cv2.distanceTransform(np.uint8(~upper),cv2.DIST_L2,3)
  # Provide boundary wrapping by modular lookup.
  ii=np.flatnonzero((abs(Z-c[2])<11)&(E-c[0]>1.0)&(np.hypot(Z-c[2],E-c[0])<13))
  if len(ii)<5:continue
  zz=Z[ii];xx=E[ii][None,:,None]+offsets[:,None,None];hh=heights[None,None,:];xx,zz,hh=np.broadcast_arrays(xx,zz[None,:,None],hh);gy=ground(xx,zz)
  scores=[];elig=[]
  for frac in [.33,.62,.92,1.0]:
   P=np.stack([xx,gy+hh*frac,zz],axis=-1);a=(P-c)@Q;norm=np.linalg.norm(a,axis=-1);u=(np.arctan2(a[...,0],-a[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(a[...,1]/norm)/np.pi)*h-.5;u=np.rint(u).astype(int)%w;v=np.clip(np.rint(v).astype(int),0,h-1);ok=~dynamic[v,u]
   d=dist[v,u];score=np.exp(-.5*(d/3.5)**2)
   if frac==1:score=.55*score+.45*np.exp(-.5*(dt[v,u]/4.5)**2)
   scores.append(score*ok);elig.append(ok)
  sc=np.sum(scores,axis=0)/np.maximum(1,np.sum(elig,axis=0));valid=np.sum(elig,axis=0)>=3
  # Evidence window actually contains fence for some candidate; do not let
  # completely occluded or unsegmented views bias the fit.
  visible=np.max(sc,axis=(0,2))>.34
  if not visible.any():continue
  rows.append({'id':p['id'],'z':c[2],'index':ii[visible],'score':sc[:,visible,:],'valid':valid[:,visible,:]})
 return rows
t=evaluate('train');h=evaluate('holdout');nb=len(bands)-1;score=np.zeros((nb,len(offsets),len(heights)));count=score.copy()
for v in t:
 for k in np.unique(bi[v['index']]):
  mask=bi[v['index']]==k;score[k]+=np.sum(v['score'][:,mask,:],axis=1);count[k]+=np.sum(v['valid'][:,mask,:],axis=1)
mean=score/np.maximum(count,.001);priorI=int(np.argmin(abs(offsets)));priorH=int(np.argmin(abs(heights-1.035)))
# Dynamic program favors minimal and smooth deviation from lamp-based prior;
# height treated globally due low-resolution mask.
def dp(H):
 val=mean[:,:,H]-.035*(offsets[None,:]/.65)**2;cost=val[0].copy();back=[]
 for k in range(1,nb):
  trans=cost[:,None]-.15*((offsets[:,None]-offsets[None,:])/.65)**2;ix=trans.argmax(0);back.append(ix);cost=val[k]+trans[ix,np.arange(len(offsets))]
 j=int(cost.argmax());out=[j]
 for x in back[::-1]:j=x[j];out.append(j)
 return cost.max()/nb,out[::-1]
best=max([(dp(j)[0]-.05*((heights[j]-1.035)/.25)**2,j,dp(j)[1]) for j in range(len(heights))],key=lambda q:q[0]);H=best[1];path=np.array(best[2]);# use only evidence-rich bands with a meaningful individual gain.
for k in range(nb):
 if count[k,priorI,priorH]<20 or mean[k,path[k],H]<mean[k,priorI,priorH]+.025:path[k]=priorI
def measure(rows,select=True):
 vals=[]
 for v in rows:
  idx=v['index'];k=bi[idx];ar=np.arange(len(idx));i=path[k] if select else np.full(len(idx),priorI);j=H if select else priorH;ok=v['valid'][i,ar,j]&v['valid'][priorI,ar,priorH]
  if ok.sum()<3:continue
  vals.append({'id':v['id'],'samples':int(ok.sum()),'prior':float(v['score'][priorI,ar,priorH][ok].mean()),'candidate':float(v['score'][i,ar,j][ok].mean())})
 return vals
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0 training fence segmentation; approximate labels','heightM':float(heights[H]),'previousHeightM':1.035,'fitTrainingViews':len(t),'holdoutViews':len(h),'bands':[{'zM':float((bands[k]+bands[k+1])/2),'offsetM':float(offsets[i]),'evidenceSamples':int(count[k,priorI,priorH]),'trainingScorePrior':float(mean[k,priorI,priorH]),'trainingScoreCandidate':float(mean[k,i,H])} for k,i in enumerate(path)],'training':measure(t),'heldout':measure(h),'limits':'Projected coarse fence-silhouette agreement, not a physical scan. Fitting opportunities bounded ±0.65m, height globally shared. Holdouts excluded from fitting.'};json.dump(report,open('rail-fit-257.json','w'),indent=2)
for k in ['training','heldout']:
 l=report[k];print(k,len(l),np.mean([q['prior'] for q in l]),np.mean([q['candidate'] for q in l]),sum(q['candidate']>q['prior'] for q in l),flush=True)
print('height',report['heightM'],'offsets',[(round(b['zM']),round(b['offsetM'],2)) for b in report['bands']])
