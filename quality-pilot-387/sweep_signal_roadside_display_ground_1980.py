"""Fit elevation from native actual lower-plaza paving surrounding measured
display using a world grid. Compare only separate source cameras, retain
whole panorama reserve64/66/70. Moving people/rail occlusions robustly gated."""
import cv2,numpy as np,json,time
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=O.parent;D=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));p=np.array(D['planeOrigin']);U=np.array(D['horizontalAxis']);N=np.array(D['frontNormal']);cv2.setNumThreads(2)
train=[62,63,65,67];check=[68,69];rows=train+check;images=[]
for i in rows:images.append(cv2.imread(str(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg")))
u=np.linspace(1.65,5.1,74);v=np.linspace(.35,3.8,74);uu,vv=np.meshgrid(u,v);world=p+uu[...,None]*U+vv[...,None]*N
def sample(y):
 P=world.copy();P[...,1]=y;colors=[];m=[]
 for i,im in zip(rows,images):
  a=P-C[i];a/=np.linalg.norm(a,axis=2,keepdims=True);loc=a@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));x=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32)
  col=cv2.remap(im,x,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32);l=col.mean(2);mask=(l>48)&(l<215)&((col.max(2)-col.min(2))<58);mask=cv2.erode(mask.astype('uint8'),np.ones((3,3),np.uint8))>0
  hp=l-cv2.GaussianBlur(l,(0,0),2.5);colors.append(hp);m.append(mask)
 return np.stack(colors),np.stack(m)
def score(h,m,pairs):
 es=[];counts=[];ncc=[]
 for i,j in pairs:
  ok=m[i]&m[j];a=h[i][ok];b=h[j][ok]
  if len(a)<100:continue
  # Retain patches with actual textured stone; reject all-flat candidates.
  ok2=(abs(a)+abs(b))>2; a=a[ok2];b=b[ok2]
  if len(a)<100:continue
  a=a/max(np.std(a),1.5);b=b/max(np.std(b),1.5)
  es.append(float(np.median(abs(a-b))));ncc.append(float(np.corrcoef(a,b)[0,1]));counts.append(len(a))
 return float(np.median(es)) if es else 10,float(np.median(ncc)) if ncc else -1,int(np.sum(counts))
pairs=[(i,j)for i in range(4)for j in range(i+1,4)];valPairs=[(i,j)for i in range(4)for j in [4,5]];rowsOut=[]
for y in np.arange(-6.75,-5.15,.045):
 h,m=sample(float(y));a,b,n=score(h,m,pairs);c,d,k=score(h,m,valPairs);rowsOut.append({'height':float(y),'trainingError':a,'trainingNCC':b,'trainingSamples':n,'validationError':c,'validationNCC':d,'validationSamples':k})
# Maximize median true highpass correlation, protect against low support.
best=max(rowsOut,key=lambda q:q['trainingNCC']-.04*q['trainingError'] if q['trainingSamples']>1500 else -10)
prior=min(rowsOut,key=lambda q:abs(q['height']+6.4));observed=min(rowsOut,key=lambda q:abs(q['height']-D['groundCandidate']))
rep={'limits':'Native photo high-pass paving texture agreement over fixed actual plan region; separate source cameras 68/69 not used for elevation selection. Whole source64/66/70 omitted. Dynamic people filtered conservatively, residual source pose errors may bias estimate. This is evidence, not survey-grade ground elevation.','trainingRows':train,'validationRows':check,'candidate':best,'priorExistingTerrain':prior,'singlePhotoGroundCandidate':observed,'curve':rowsOut}
(O/'stairwell-display-ground-sweep-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='curve'})
