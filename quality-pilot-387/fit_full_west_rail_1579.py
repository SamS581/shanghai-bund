"""Candidate static river-edge guardrail trace from training-camera
photometric line contrast and semantic fence/wall labels. Ground profile
1570. Independent held-out train-camera validation. No exact surveyed
position; reject low confidence or discontinuity; no invented crossing."""
import cv2,numpy as np,json,time
from pathlib import Path
from functools import lru_cache
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-rail-1579';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));q=np.load(S/'west-full-corrected-1559-private.npz');C=q['C'];R=q['R'];g=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');path=g['cameraPath'];ss=g['cameraStation'];st=g['station'];yy=g['smoothedY'];files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};cv2.setNumThreads(2)
@lru_cache(maxsize=10)
def im(i):
 a=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2);a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f4')/255
 l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);return a,l
def chart(s,lat,h):
 s=np.asarray(s);x=np.interp(s,ss,path[:,0]);z=np.interp(s,ss,path[:,1]);x1=np.interp(np.clip(s+1.8,0,ss[-1]),ss,path[:,0]);x0=np.interp(np.clip(s-1.8,0,ss[-1]),ss,path[:,0]);z1=np.interp(np.clip(s+1.8,0,ss[-1]),ss,path[:,1]);z0=np.interp(np.clip(s-1.8,0,ss[-1]),ss,path[:,1]);d=np.maximum(np.hypot(x1-x0,z1-z0),1e-8);return np.stack([x-(z1-z0)/d*lat,np.interp(s,st,yy)+h,z+(x1-x0)/d*lat],-1)
def sample(P0,i):
 a,l=im(i);q=(P0-C[i])@R[i];d=np.linalg.norm(q,axis=-1);u=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-7),-1,1))/np.pi;H,W=a.shape;x=(u*W-.5).astype('f4');y=(v*H-.5).astype('f4');out=cv2.remap(a,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);H,W=l.shape;lab=cv2.remap(l,(u*W-.5).astype('f4'),(v*H-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);return out,lab
# Rectangular grid of candidate lateral offsets and top guard heights.
# Source cameras look through near actual fence and beyond, so line
# darkness alone is not accepted: require fence/wall labels and cross
# view response. Geographic edge can be absent at terminal/stair.
lats=np.arange(-12.,-2.4,.20);heights=np.arange(.72,1.38,.11);rows=[]
for center in np.arange(5,ss[-1]-2,5):
 ST,L,H=np.meshgrid(np.linspace(center-2,center+2,21),lats,heights,indexing='ij');P0=chart(ST,L,H);shape=P0.shape[:-1];P0=P0.reshape(shape[0],-1,3);d=np.abs(ss-center);tr=[int(i)for i in np.argsort(d)if d[i]<17 and i%5!=2][:7];test=[int(i)for i in np.argsort(d)if d[i]<17 and i%5==2][:3]
 if len(tr)<3 or not test:continue
 def score(ids):
  val=[];sem=[]
  for i in ids:
   a,l=sample(P0,i);lo,_=sample(P0-[0,.17,0],i);hi,_=sample(P0+[0,.17,0],i);_,l0=sample(P0-[0,.55,0],i);_,l1=sample(P0-[0,.30,0],i)
   # Dark or bright top horizontal bar relative background.
   contrast=np.maximum(abs(a-(lo+hi)*.5),.6*abs(lo-hi));good=((l==3)|(l==4)|(l0==3)|(l0==4)|(l1==3)|(l1==4))
   val.append(np.mean(np.minimum(contrast,.35),axis=0));sem.append(np.mean(good,axis=0))
  V=np.array(val);M0=np.array(sem);S=np.median(V,axis=0)+.17*np.median(M0,axis=0);return S.reshape(shape[1:]),np.median(M0,axis=0).reshape(shape[1:]),np.mean((V>.025)&(M0>.22),axis=0).reshape(shape[1:])
 v,sem,votes=score(tr);res,rs,rv=score(test);i,j=np.unravel_index(np.argmax(v),v.shape);tr0=float(v[i,j]);rr=float(res[i,j]);baseline=float(np.median(res));qual=(sem[i,j]>.22 and votes[i,j]>.45 and rs[i,j]>.17 and rv[i,j]>.25 and rr>=baseline+.018 and i not in(0,len(lats)-1));pt=chart(np.asarray(center),lats[i],heights[j]);rows.append({'stationM':float(center),'candidateLateralM':float(lats[i]),'candidateHeightM':float(heights[j]),'candidateTopXYZ':pt.tolist(),'trainScore':tr0,'trainSemanticFraction':float(sem[i,j]),'trainFractionAgreeingViews':float(votes[i,j]),'reserveScore':rr,'reserveMedianCandidateScore':baseline,'reserveSemanticFraction':float(rs[i,j]),'candidateQualifiedLocal':bool(qual)});print('rail',rows[-1],flush=True)
# Reject isolated candidates and large lateral jumps; don't extend
# through missing evidence. This results in short coherent segments,
# not a claim full continuous rail.
for i,a in enumerate(rows):
 adjacent=[z for z in rows[max(0,i-2):i+3]if z is not a and z['candidateQualifiedLocal']and abs(z['candidateLateralM']-a['candidateLateralM'])<1.4 and abs(z['stationM']-a['stationM'])<=10]
 a['selectedNeighborConsistent']=bool(a['candidateQualifiedLocal']and adjacent)
rep={'rows':rows,'localQualifiedCount':sum(q['candidateQualifiedLocal']for q in rows),'neighborConsistentCount':sum(q['selectedNeighborConsistent']for q in rows),'limits':'Image-line candidates and coarse semantic support, independent geometry reserve within train; not ground truth railing fit. Candidate may capture wall, curb, temporary rail or other edges; no exact cross section or full route claimed.'};(D/'rail-1579-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='rows'},flush=True)
