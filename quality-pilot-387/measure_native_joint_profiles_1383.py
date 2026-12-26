"""Measure physical narrow-joint reflectance profiles from actual native
training source line segments. Reject broad stripe edges and inconsistent
color flanks. Four cameras reserved separately for verification. Width
derived from metric projection, not physical caliper measurement."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');d=p/'native-joints-1381';o=d/'rectangle-fit-1382';Q=json.load(open(d/'segments-1381-private.json'));J=json.load(open(p/'fixture-fit-1380/poses-1380-private.json'))['poses'];G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];P=json.load(open(o/'rectangular-joints-1382-public.json'));train={r['name'] for r in P['rows'] if r['role']=='fit'};theta=P['orientationRadians'];cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(X,q,W,H):
 xyz=np.stack([X[...,0],gy(X[...,0],X[...,1]),X[...,1]],-1);Y=(xyz-np.asarray(q['C']))@np.asarray(q['R']).T;uv=Y[...,:2]/np.maximum(Y[...,2,None],.01);r2=(uv*uv).sum(-1);k1,k2=q['radial'];uv*=1+k1*r2[...,None]+k2*r2[...,None]**2;fx,fy,cx,cy=np.asarray(q['Knormalized'])*[W,H,W,H];return uv*[fx,fy]+[cx,cy]
D=np.linspace(-.085,.085,171);profiles=[];rows=[]
for name in sorted({z['camera'] for z in Q}):
 # Use source original resolution if available; the SfM image is half
 # resolution, but its coordinate model is already normalized.
 path=p/'images'/name;im=cv2.imread(str(path));h,w=im.shape[:2];gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4')/255
 mask=cv2.imread(str(p/'ground-masks-1356'/(name+'.png')),0)>0;q=J[name];out=[]
 for r in Q:
  if r['camera']!=name:continue
  X=np.array(r['endpointsXZ']);v=X[1]-X[0];v/=np.linalg.norm(v);n=np.array([-v[1],v[0]]);cen=X[0]+np.linspace(.22,.78,6)[:,None]*(X[1]-X[0]);X=cen[:,None,:]+D[None,:,None]*n;uv=project(X,q,w,h);x=uv[...,0].astype('f4');y=uv[...,1].astype('f4');sz=cv2.remap(mask.astype('u1'),x,y,cv2.INTER_NEAREST)>0
  if sz.mean()<.99:continue
  if np.min(np.linalg.norm(uv[:,85]-uv[:,100],axis=-1))<1.2:continue # require enough source pixels across 15 mm
  z=cv2.remap(gray,x,y,cv2.INTER_LINEAR);z=np.median(z,axis=0);l=np.mean(z[:32]);r=np.mean(z[-32:]);flank=(l+r)/2
  if flank<.23 or flank>.78 or abs(l-r)>.045:continue
  f=gaussian_filter1d(z,1.25);i0=65+np.argmin(f[65:106]);mid=D[i0];depth=1-f[i0]/flank
  if not .065<depth<.55:continue
  pr=np.interp(D+mid,D,z,left=flank,right=flank)/flank
  # Half-maximum width; limit broad band shadow and reject nonlocalized minima.
  tt=pr<1-depth*.5;idx=85;lo=hi=idx
  while lo>0 and tt[lo-1]:lo-=1
  while hi<170 and tt[hi+1]:hi+=1
  width=(hi-lo+1)*.001
  if not .003<=width<=.044:continue
  if np.mean(pr[:25])<.94 or np.mean(pr[-25:])<.94:continue
  out.append((pr,width,depth))
 if not out:continue
 widths=[r[1] for r in out];depths=[r[2] for r in out];row={'name':name,'role':'fit' if name in train else 'geometry-reserve','segments':len(out),'medianFWHMM':float(np.median(widths)),'medianRelativeDarkness':float(np.median(depths))};rows.append(row);print(row,flush=True)
 for r in out:profiles.append((name,*r))
T=[r for r in profiles if r[0] in train];R=[r for r in profiles if r[0] not in train];assert len(T)>=30 and len(R)>=15,(len(T),len(R));w0=float(np.median([z[2] for z in T]));w1=float(np.median([z[2] for z in R]));k0=float(np.median([z[3] for z in T]));k1=float(np.median([z[3] for z in R]));qual=bool(abs(w1-w0)<.012 and abs(k1-k0)<.10)
rep={'trainingSegments':len(T),'geometryReservedSegments':len(R),'trainingMedianFWHMM':w0,'reservedMedianFWHMM':w1,'trainingRelativeDarkness':k0,'reservedRelativeDarkness':k1,'qualifiedProfile':qual,'rows':rows,'limits':'Half-resolution source imagery and approximate ground projection; observed profile FWHM is an upper-bound proxy due optical blur. No exact groove depth recovered. Relative observed luminance, not true albedo or measured shadow.'};(o/'joint-profiles-1383-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(o/'joint-profiles-1383-private.npz',offsetM=D,trainMedian=np.median([z[1] for z in T],axis=0),reserveMedian=np.median([z[1] for z in R],axis=0));print(rep,flush=True)
