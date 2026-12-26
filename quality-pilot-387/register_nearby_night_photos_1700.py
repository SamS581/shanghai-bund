"""Attempt actual cross-time geometry registration of nearby 2025 night photos
using static, calibrated 2026 panorama feature tracks. Provider orientation is
only a pose prior. Whole-photo appearance is untouched; held-out matched
points test each fitted camera. Reject insufficient matches/poor pose.
"""
from pathlib import Path
import json, numpy as np, cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-day-night-source-audit-1689/acquired-lighting-private';O=J/'signal-local-night-registration-1700';O.mkdir(exist_ok=True)
cv2.setNumThreads(2);sift=cv2.SIFT_create(nfeatures=7500,contrastThreshold=.005,edgeThreshold=12);clahe=cv2.createCLAHE(clipLimit=3.,tileGridSize=(8,8));bf=cv2.BFMatcher()
d=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=d['C'],d['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));reg=json.load(open(J/'camera-registration-1505/registration-1505-public.json'));B=np.array(reg['providerRotationBasis']);origin=json.load(open(J/'checkpoint-733-journey-geographic-and-source.json'))['originWGS84'];reflist=list(range(51,57))
W,H=1440,1080;F=.58*W;yy,xx=np.mgrid[:H,:W];ux=(xx+.5-W/2)/F;uy=(yy+.5-H/2)/F
def feat(im,mask=None):
 g=clahe.apply(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY));return sift.detectAndCompute(g,mask)
def poseprior(row):
 q=row['metadata'];M=Rotation.from_rotvec(q['computed_rotation']).as_matrix()@B
 # provider's transformed column 2 matches published computed heading.
 # Perspective right/down/forward columns are -column0,-column1,+column2.
 Q=M@np.diag([-1.,-1.,1.])
 lon,lat=q['computed_geometry']['coordinates'];xz=[(lon-origin['lon'])*origin['metersPerDegLon'],(origin['lat']-lat)*origin['metersPerDegLat']]
 c=np.array([xz[0],-1.25,xz[1]]);return c,Q
panos={};lab={}
for i in reflist:
 p=J/'original-panoramas-1497'/(cams[i]['id']+'.jpg')
 if not p.exists():continue
 im=Image.open(p);im.draft('RGB',(3840,1920));panos[i]=np.asarray(im.convert('RGB'))
 lab[i]=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-static.png').convert('L'))
def crop(i,Q):
 ray=Q[:,2][None,None,:]+ux[:,:,None]*Q[:,0][None,None,:]+uy[:,:,None]*Q[:,1][None,None,:];ray/=np.linalg.norm(ray,axis=-1,keepdims=True);loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(loc[...,1].clip(-1,1));i0=panos[i];h,w=i0.shape[:2];mx=(th/(2*np.pi)*w-.5).astype('f4');my=((.5-el/np.pi)*h-.5).astype('f4');im=cv2.remap(i0,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 h,w=lab[i].shape;mask=cv2.remap(lab[i],(th/(2*np.pi)*w-.5).astype('f4'),((.5-el/np.pi)*h-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);mask=np.uint8(mask>0)*255
 return im,mask
def worldray(k,Q):
 x,y=k.pt;v=Q@np.array([(x+.5-W/2)/F,(y+.5-H/2)/F,1]);return v/np.linalg.norm(v)
def triang(vs):
 # intersect rays, remove independently bad reference matches, require
 # parallax and positive distance; candidate residual measured in pixels.
 if len(vs)<2:return None
 best=None
 from itertools import combinations
 for pair in combinations(vs,2):
  dirs=np.array([v[1]for v in pair]);cent=C[[v[0]for v in pair]]
  if np.linalg.norm(cent[0]-cent[1])<2.6:continue
  ang=np.arccos(np.clip(dirs[0]@dirs[1],-1,1)); 
  if ang<.0015:continue
  P=np.eye(3)[None,:,:]-dirs[:,:,None]*dirs[:,None,:]
  x=np.linalg.lstsq(P.sum(0),np.einsum('nij,nj->i',P,cent),rcond=None)[0]
  qs=np.array([x-C[v[0]]for v in vs]);rs=np.array([v[1]for v in vs]);depth=(qs*rs).sum(-1);err=np.linalg.norm(np.cross(qs,rs),axis=1)/np.maximum(depth,1e-6)*F
  ok=(depth>2)&(depth<1800)&(err<2.4)
  if ok.sum()<2:continue
  rank=(int(ok.sum()),-float(np.median(err[ok])))
  if best is None or rank>best[0]:best=(rank,x,ok)
 if best is None:return None
 ok=best[2];dirs=np.array([v[1]for v,k in zip(vs,ok)if k]);cent=C[[v[0]for v,k in zip(vs,ok)if k]];P=np.eye(3)[None,:,:]-dirs[:,:,None]*dirs[:,None,:];x=np.linalg.lstsq(P.sum(0),np.einsum('nij,nj->i',P,cent),rcond=None)[0]
 return x,float(np.linalg.norm(x-cent.mean(0))),int(ok.sum())
st=np.load(J/'west-full-static-stereo-1586/west-stereo-1586-private.npz');from scipy.spatial import cKDTree
xyz=st['xyz'];tree=cKDTree(xyz)
rows=[]
for row in json.load(open(A/'api-acquisition-private.json'))['verified']:
 if row['group']!='night':continue
 nm=row['file'].removesuffix('.jpg');c0,Q=poseprior(row);night=np.asarray(Image.open(A/row['file']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS));K,D=feat(night)
 if D is None:continue
 matches={};counts={}
 for i in panos:
  im,mask=crop(i,Q);k,d=feat(im,mask)
  if d is None:continue
  fwd=bf.knnMatch(D,d,k=2);rev=bf.knnMatch(d,D,k=2);rr={m.queryIdx:m.trainIdx for m,n in rev if m.distance<.88*n.distance}
  ok=[m for m,n in fwd if m.distance<.87*n.distance and rr.get(m.trainIdx)==m.queryIdx]
  if len(ok)>=12:
   u=np.array([K[m.queryIdx].pt for m in ok]);v=np.array([k[m.trainIdx].pt for m in ok]);_,inl=cv2.findFundamentalMat(u,v,cv2.FM_RANSAC,3.,.99,5000)
   if inl is not None and inl.sum()>=10:ok=[m for m,b in zip(ok,inl.ravel())if b]
  counts[i]=len(ok)
  for m in ok:matches.setdefault(m.queryIdx,[]).append((i,worldray(k[m.trainIdx],Q)))
 nr=[];world=[];pix=[]
 for key,vs in matches.items():
  if len(vs)<2:continue
  z=triang(vs)
  if z is None:continue
  xyz,dep,support=z
  if support==2:
   dist,_=tree.query(xyz);
   if dist>max(.35,.015*dep):continue
  # plausible observed static feature above/beside promenade, not sky.
  if not -5<xyz[1]<700 or np.linalg.norm(xyz-c0)>1800:continue
  world.append(xyz);pix.append(K[key].pt);nr.append((dep,support))
 P=np.array(world);p=np.array(pix);res={'name':nm,'matchesByReference':counts,'triangulated':len(P),'sourceKeypoints':len(K),'providerC':c0.tolist(),'status':'insufficient'}
 if len(P)>=10:
  rng=np.random.default_rng(1698);order=rng.permutation(len(P));reserve=order[::4];train=np.setdiff1d(order,reserve); 
  def project(x):
   c=c0+x[:3];rot=Rotation.from_rotvec(x[3:6]).as_matrix()@Q;z=(P-c)@rot;f=F*np.exp(x[6]);return z[:,:2]/np.maximum(z[:,2,None],.001)*f+[W/2,H/2],z[:,2]
  def obj(x,ids):
   xy,z=project(x);return np.r_[((xy-p)[ids]).ravel(),((x[:3]/[10,1.5,10])*2),x[3:6]*3]
  bound=np.array([15.,2.2,15.,.35,.35,.35,.45]);x0=np.zeros(7);old,z=project(x0)
  fit=least_squares(obj,x0,args=(train,),bounds=(-bound,bound),loss='soft_l1',f_scale=5.,max_nfev=200).x;xy,z=project(fit);err=np.linalg.norm(xy-p,axis=1);prev=np.linalg.norm(old-p,axis=1)
  res.update({'trainCount':len(train),'reserveCount':len(reserve),'priorReserveMedianPx':float(np.median(prev[reserve])),'fitReserveMedianPx':float(np.median(err[reserve])),'fitTrainMedianPx':float(np.median(err[train])),'reserveWithin5px':int((err[reserve]<5).sum()),'translationCorrection':fit[:3].tolist(),'focalPx1440':float(F*np.exp(fit[6])),'status':'candidate' if np.median(err[reserve])<5 and np.median(err[train])<4 and np.all(z>0) else 'rejected','registeredC':(c0+fit[:3]).tolist(),'rightDownForward':(Rotation.from_rotvec(fit[3:6]).as_matrix()@Q).tolist()})
  np.savez_compressed(O/(nm+'-tracks-private.npz'),P=P,p=p,train=train,reserve=reserve,pred=xy,priorPred=old)
  preview=night.copy()
  for i,(a,b)in enumerate(zip(p,xy)):
   aa=tuple(np.rint(a).astype(int));bb=tuple(np.rint(b).astype(int));color=(0,255,0)if i in reserve else (255,190,20);cv2.circle(preview,aa,4,color,1);cv2.line(preview,aa,bb,color,1)
  Image.fromarray(preview).resize((720,540)).save(O/(nm+'-overlay-private.jpg'),quality=90)
 rows.append(res)
 print(nm,counts,len(P),res.get('status'),res.get('fitReserveMedianPx'),flush=True)
 (O/'night-local-camera-private.json').write_text(json.dumps({'rows':rows,'limits':'Provider pose prior and triangulated static panorama features; matched control point reserve only, not full independently registered photos. Candidate threshold 5px median on 1440 pixel wide photo.'},indent=2))
 (O/'night-local-camera-public.json').write_text(json.dumps({'rows':[{k:v for k,v in r.items()if k not in ('providerC','registeredC','rightDownForward','translationCorrection')}for r in rows],'limits':'Geometry registration screening, no new color or illumination fit.'},indent=2))
