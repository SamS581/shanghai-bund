"""Dense direct planar alignment of static photographic ground across
the expanded west panorama network. Geometry-reserved train cameras
excluded from the elevation fit, whole-photo appearance reserve excluded
entirely. Plane-search estimate, not a terrain survey. No source pixels
published; retain support and withheld contrast metrics."""
import cv2,numpy as np,json,time
from pathlib import Path
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-ground-direct-1570';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));z=np.load(S/'west-full-corrected-1559-private.npz');C=z['C'].astype('f4');R=z['R'].astype('f4');path=C[:,[0,2]];ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))];files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};assert [q['id']for q in cam]==json.load(open(M/'camera-order-1564-private.json'))
prev=json.load(open(P/'west-join-ground-1527/join-ground-1527-public.json'));a0=np.array(prev['planeABC']);base0=np.array(prev['baseXZ']);cv2.setNumThreads(2)
@lru_cache(maxsize=10)
def image(i):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_4);assert im is not None
 l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);good=(l<2)&(m>0);return im.astype('f4')/255,good.astype('u1')
def sample(P0,i):
 im,m=image(i);q=(P0-C[i])@R[i];d=np.linalg.norm(q,axis=-1);u=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi);v=.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-7),-1,1))/np.pi
 hh,ww=im.shape[:2];x=(u*ww/2/np.pi-.5).astype('f4');y=(v*hh-.5).astype('f4');col=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 hh,ww=m.shape;mx=(u*ww/2/np.pi-.5).astype('f4');my=(v*hh-.5).astype('f4');good=(cv2.remap(m,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0)&(d>2.8)&(d<15.)&(C[i,1]-P0[...,1]>2.6)&(C[i,1]-P0[...,1]<6.3)
 good&=(col.max(-1)<.99)
 return col,good
def point(s):return np.array([np.interp(s,ss,path[:,0]),np.interp(s,ss,path[:,1])])
# Source camera disjoint holdout reserve and local ground grid.
rows=[];positions=[];scoreProfiles=[];st=time.time()
for center in np.arange(6.,ss[-1]-2,12.):
 p0=point(center);forward=point(min(center+4,ss[-1]))-point(max(center-4,0));forward/=np.linalg.norm(forward);lat=np.array([-forward[1],forward[0]])
 uu,vv=np.meshgrid(np.arange(-6.,6.01,.18),np.arange(-5.,5.01,.18));xz=p0+uu[...,None]*forward+vv[...,None]*lat
 # nearest cameras by actual station; require all samples ground masks.
 d=np.abs(ss-center);tr=[int(i)for i in np.argsort(d)if i%5!=2 and d[i]<19][:8];te=[int(i)for i in np.argsort(d)if i%5==2 and d[i]<19][:3]
 if len(tr)<3 or not te:continue
 # Ground height default from source camera y minus earlier measured
 # median camera offset. Search dense candidates around this prior.
 hprior=float(np.median(C[tr,1])-4.0)
 if center<24:
  hprior=float(a0[0]*(p0[0]-base0[0])+a0[1]*(p0[1]-base0[1])+a0[2])
 heights=np.linspace(hprior-.85,hprior+.85,35)
 def gather(h,ids):
  # use local previous measured slope directions; only apply slope
  # at initial overlap, otherwise horizontal tile is a hypothesis.
  yy=np.full(uu.shape,h,'f4')
  if center<24:yy+=a0[0]*(xz[...,0]-p0[0])+a0[1]*(xz[...,1]-p0[1])
  P0=np.stack([xz[...,0],yy,xz[...,1]],-1).astype('f4');im=[];mask=[]
  for i in ids:
   a,b=sample(P0,i);im.append(a);mask.append(b)
  return np.stack(im),np.stack(mask)
 def compare(V,S):
  k=S.sum(0)>=3
  with np.errstate(all='ignore'):
   import warnings
   with warnings.catch_warnings():
    warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(np.where(S[...,None],V,np.nan),axis=0)
  med=np.nan_to_num(med);err=np.abs(V-med).mean(-1);good=S&k[None];per=np.sum(err*good,axis=0)/np.maximum(good.sum(0),1)
  if k.sum()<90:return 1e3,int(k.sum()),med,k,per
  # Penalize poor support, cap extreme outliers.
  loss=float(np.median(per[k])+.045*(1-k.mean())+.035*np.mean(np.minimum(per[k],.25)))
  return loss,int(k.sum()),med,k,per
 scores=[];cache=[]
 for h in heights:
  v,m=gather(h,tr);a=compare(v,m);scores.append(a[:2]);cache.append(a)
 ix=int(np.argmin([o[0]for o in scores]));best=float(heights[ix]);a=cache[ix];i0=int(np.argmin(abs(heights-hprior)));b=cache[i0]
 vh,mh=gather(best,te);v0,m0=gather(float(heights[i0]),te)
 ok=(mh&m0)&a[3][None]&b[3][None]
 eligible=int(ok.sum());e1=float(np.abs(vh-a[2]).mean(-1)[ok].mean())if eligible else None;e0=float(np.abs(v0-b[2]).mean(-1)[ok].mean())if eligible else None
 # If a local height wins only by losing source overlap or poor heldout
 # match, retain prior. Bound-hitting estimates remain uncertain.
 select=eligible>=100 and e1 is not None and e0 is not None and e1<=e0*1.015 and ix not in (0,len(heights)-1) and a[1]>=.72*b[1]
 selected=best if select else hprior
 row={'stationM':float(center),'centerXZ':p0.tolist(),'trainCameraCount':len(tr),'geometryReserveCameraCount':len(te),'priorY':hprior,'bestCandidateY':best,'selectedY':selected,'candidateAccepted':bool(select),'trainSupportedGridPoints':a[1],'priorSupportedGridPoints':b[1],'trainLoss':a[0],'priorTrainLoss':b[0],'reserveCommonSamples':eligible,'reserveCandidateMAE':e1,'reservePriorMAE':e0,'searchBoundary':ix in(0,len(heights)-1)};rows.append(row);positions.append(p0);scoreProfiles.append(np.array([heights,[q[0]for q in scores],[q[1]for q in scores]]));print('direct ground',len(rows),row,round(time.time()-st,1),flush=True)
raw=np.array([q['selectedY']for q in rows]);s=np.array([q['stationM']for q in rows]);sm=gaussian_filter1d(raw,.65,mode='nearest')
# Keep the documented approximate old join height, clamp neighboring slope.
for i in range(1,len(sm)):
 sm[i]=np.clip(sm[i],sm[i-1]-.065*(s[i]-s[i-1]),sm[i-1]+.065*(s[i]-s[i-1]))
for q,y in zip(rows,sm):q['smoothedCandidateY']=float(y)
rep={'cameraNetworkLengthM':float(ss[-1]),'tileCount':len(rows),'acceptedLocalHeights':sum(q['candidateAccepted']for q in rows),'reserveCameraDisjoint':True,'trainingCameraCount':len(cam),'rows':rows,'method':'Joint real-image static ground correspondence over local planar height hypotheses, discrete per-tile fit, independent camera reserve, regularized profile. Not ground truth, source camera height/pose and dynamic masks uncertain. No navigability guarantee.'};(D/'direct-ground-1570-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(D/'direct-ground-profile-private.npz',station=s,selectedY=raw,smoothedY=sm,centers=np.array(positions),scoreProfiles=np.array(scoreProfiles),cameraPath=path,cameraStation=ss)
print('direct fit complete',rep['tileCount'],rep['acceptedLocalHeights'],flush=True)
