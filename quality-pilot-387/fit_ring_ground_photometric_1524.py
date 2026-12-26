"""Independent plane-height sweep for the actual mapped pedestrian ring.
Use train-role capture pixels only, freeze camera-disjoint fit and
geometry-reserve pairs, no appearance holdout. Compare local highpass
gradient structure on common ground patches under candidate heights."""
import numpy as np,cv2,json,time
from pathlib import Path
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-ring-ground-1524';D.mkdir(exist_ok=True)
r=json.load(open(P/'pearl-ring-physical-1523/ring-physical-1523-public.json'));center=np.array(r['centerXZ']);R0=r['publishedDiameterM']/2;Y=r['deckY']
n=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));cam=[q for q in n if q.get('sequence')=='r2KyS04ZVvRltxAJsOonIe' and q['role']=='train-candidate']
cam=[q for q in cam if abs(np.linalg.norm(np.array([q['candidateCameraLocalM'][0],q['candidateCameraLocalM'][2]])-center)-R0)<3.8];C=np.array([[q['candidateCameraLocalM'][0],q['candidateCameraLocalM'][2]]for q in cam]);R=np.array([q['rotationCameraToWorld']for q in cam])
files={f.stem:f for folder in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in folder.glob('*.jpg')}
cv2.setNumThreads(2);rng=np.random.default_rng(1524)
# Camera-disjoint roles, preselected by geographic angle sector and order.
order=np.argsort(np.arctan2(C[:,1]-center[1],C[:,0]-center[0]));roles=np.zeros(len(C),bool);roles[order[np.arange(len(C))%4>=2]]=True
pairs=[];used=set()
for hold in [False,True]:
 pool=np.flatnonzero(roles==hold)
 for i in pool:
  if int(i)in used:continue
  dd=np.linalg.norm(C-C[i],axis=1);choices=[int(j)for j in pool if j!=i and j not in used and 2.3<dd[j]<8.]
  if not choices:continue
  j=min(choices,key=lambda j:abs(dd[j]-4.0))
  pairs.append((int(i),j,hold));used.update([int(i),j])
assert sum(x[2]for x in pairs)>=8 and sum(not x[2]for x in pairs)>=8
# Spread pairs along ring; avoid repeated local clusters if possible.
HE=np.arange(1.5,5.41,.1);N=128;PITCH=.09;g=(np.arange(N,dtype='f4')+.5-N/2)*PITCH;GX,GZ=np.meshgrid(g,g)
def project(P0,h,i,W,H):
 xyz=np.stack([P0[...,0]-C[i,0],np.full(P0.shape[:-1],-h),P0[...,1]-C[i,1]],-1).astype('f4')@R[i].astype('f4')
 L=np.linalg.norm(xyz,axis=-1);xx=np.mod(np.arctan2(xyz[...,0],-xyz[...,2]),2*np.pi)*W/(2*np.pi)-.5;yy=(.5-np.arcsin(np.clip(xyz[...,1]/np.maximum(L,1e-6),-1,1))/np.pi)*H-.5
 return xx.astype('f4'),yy.astype('f4'),L
def load(i):
 a=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_4);assert a is not None;gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f4')/255.;return gray
def hp(x):return x-cv2.GaussianBlur(x,(0,0),2.0)
scores=[];rows=[];t0=time.time()
for i,j,isReserve in pairs:
 a,b=load(i),load(j);H,W=a.shape;mid=(C[i]+C[j])/2;pts=np.stack([GX+mid[0],GZ+mid[1]],-1);ring=np.linalg.norm(pts-center,axis=-1);d0=np.linalg.norm(pts-C[i],axis=-1);d1=np.linalg.norm(pts-C[j],axis=-1);geom=(abs(ring-R0)<3.45)&(d0>1)&(d0<8.)&(d1>1)&(d1<8.)
 curve=[];blocks=[]
 for h in HE:
  x,y,_=project(pts,h,i,W,H);p=cv2.remap(a,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);x2,y2,_=project(pts,h,j,b.shape[1],b.shape[0]);q=cv2.remap(b,x2,y2,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);dp=hp(p);dq=hp(q)
  # Block texture correlation robust to broad brightness shifts and moving
  # people; only lower-half original source rays and mapped deck interior.
  ok=geom&(y>H*.56)&(y<H*.88)&(y2>b.shape[0]*.56)&(y2<b.shape[0]*.88);val=[]
  for k in range(0,N,16):
   for l in range(0,N,16):
    z=ok[k:k+16,l:l+16]
    if z.sum()<140:continue
    u=dp[k:k+16,l:l+16][z];v=dq[k:k+16,l:l+16][z];u-=u.mean();v-=v.mean();su=np.sqrt(np.mean(u*u));sv=np.sqrt(np.mean(v*v))
    if min(su,sv)<.004:continue
    val.append(float(np.mean(u*v)/(su*sv+1e-9)))
  curve.append(float(np.quantile(val,.70)) if len(val)>=5 else -.3);blocks.append(len(val))
 curve=np.array(curve);scores.append(curve);best=int(np.argmax(curve));rows.append({'i':i,'j':j,'geometryReserve':isReserve,'baselineM':float(np.linalg.norm(C[i]-C[j])),'bestHeightM':float(HE[best]),'peakCorrelation':float(curve[best]),'eligibleBlocks':blocks[best]});print(rows[-1],round(time.time()-t0,1),flush=True)
 cur=np.asarray(scores);np.savez_compressed(D/'ring-ground-partial-private.npz',heights=HE,scores=cur)
scores=np.asarray(scores);reserve=np.array([q['geometryReserve']for q in rows]);ok=np.array([q['peakCorrelation']>.20 and q['eligibleBlocks']>=6 for q in rows]);tr=~reserve&ok;te=reserve&ok
def stats(sel):
 s=scores[sel];c=np.median(s,axis=0);k=int(np.argmax(c));return {'qualifyingPairs':int(sel.sum()),'peakHeightM':float(HE[k]),'peakMedianCorrelation':float(c[k]),'curve':c.tolist()}
fit=stats(tr);held=stats(te);k=int(np.argmin(abs(HE-fit['peakHeightM'])));rep={'allPairs':len(rows),'fitPairs':int((~reserve).sum()),'reservePairs':int(reserve.sum()),'fit':fit,'reserve':held,'reservedMedianCorrelationAtFitHeight':float(np.median(scores[te,k])),'heightHypothesesM':HE.tolist(),'rows':rows,'limits':'Geometry-only planar photometric fit, train-role source photos; relative device height, not survey altitude. Crowds and varying lighting may bias it. Reserve pairs share no fit cameras. Reject selection if fit and reserve peaks disagree materially.'}
(D/'ring-ground-1524-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(D/'ring-ground-1524-private.npz',heights=HE,scores=scores,reserve=reserve)
print(rep,flush=True)
