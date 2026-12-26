"""Lower Signal Tower plaza/road/terrain candidate from source panoramas.
Two disjoint training camera groups: independent plane-cost minima,
local semantic agreement and color agreement; no appearance reserves.
Do not infer a continuous walk or surface outside supported cells."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import cv2,numpy as np,json,time,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'signal-lower-ground-1599';D.mkdir(exist_ok=True)
S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));z=np.load(S/'west-full-corrected-1559-private.npz');C=z['C'].astype('f4');R=z['R'].astype('f4')
files={f.stem:f for fo in [P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};cv2.setNumThreads(2)
A=[38,42,46,50,54,58,62,66];B=[40,44,48,52,56,60,64,68]
W,H=1920,960;cache={}
for i in A+B:
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);lab=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);lab=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_NEAREST)
 valid=(m>0)&np.isin(lab,[0,1,9]);cache[i]=(im.astype('f4')[:,:,::-1]/255, np.where(valid,lab,255).astype('u1'))
# Hidden lower area only; exclude the upper walking candidate and mapped buildings.
step=.40;xx=np.arange(112.,190.,step,dtype='f4');zz=np.arange(458.,547.,step,dtype='f4');X,Z=np.meshgrid(xx,zz);shape=X.shape;V=np.stack([X,np.zeros_like(X),Z],-1)
G=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');dist=cKDTree(G['cameraPath']).query(V[:,:,[0,2]].reshape(-1,2))[0].reshape(shape)
eligible=dist>4.
# Independent map only for masking, not claiming its alignment exact.
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];root=ET.parse(P/'map/journey-corridor.osm').getroot();nodes={q.get('id'):((float(q.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(q.get('lat')))*o['metersPerDegLat'])for q in root.findall('node')}
m=np.zeros(shape,'u1')
for way in root.findall('way'):
 tags={q.get('k'):q.get('v')for q in way.findall('tag')}
 if tags.get('building') is None:continue
 try: poly=np.array([nodes[q.get('ref')]for q in way.findall('nd')])
 except KeyError:continue
 if len(poly)<4 or not np.allclose(poly[0],poly[-1]):continue
 if poly[:,0].max()<xx[0]-3 or poly[:,0].min()>xx[-1]+3 or poly[:,1].max()<zz[0]-3 or poly[:,1].min()>zz[-1]+3:continue
 pp=np.round((poly-[xx[0],zz[0]])/step).astype('i4');cv2.fillPoly(m,[pp],1)
m=cv2.dilate(m,np.ones((5,5),'u1'));eligible&=m==0
Y=np.arange(-6.4,-1.6,.2,dtype='f4')
def proj(Q,i):
 q=(Q-C[i])@R[i];d=np.linalg.norm(q,axis=-1);u=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-7),-1,1))/np.pi)*H-.5).astype('f4');return u,v,d
def sample(Q,i):
 u,v,d=proj(Q,i);im,lab=cache[i];rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=eligible&(d>8)&(d<95)&(l<10);return rgb,np.where(valid,l,255).astype('u1')
def eval_group(vals,ids):
 ds=[];vs=[]
 for ii in range(len(ids)):
  for jj in range(ii+1,len(ids)):
   i,j=ids[ii],ids[jj];base=np.linalg.norm(C[i]-C[j])
   if not 10<base<32:continue
   rgb,l=vals[i];rgb2,l2=vals[j];ok=(l==l2)&(l<10)
   d=np.mean(abs(rgb-rgb2),axis=-1);w=cv2.boxFilter(ok.astype('f4'),-1,(3,3));cost=cv2.boxFilter(d*ok,-1,(3,3))/np.maximum(w,.01);ok&=w>.50
   ds.append(np.where(ok,cost,1.));vs.append(ok)
 d=np.sort(np.array(ds),axis=0);n=np.sum(vs,axis=0);return np.where(n>=3,np.mean(d[:3],axis=0)+.012/(n+.1),1.).astype('f4'),n
t=time.time();ca=[];cb=[];na=[];nb=[]
for y in Y:
 V[:,:,1]=y;vals={i:sample(V,i)for i in A+B};a,nn=eval_group(vals,A);b,n=eval_group(vals,B);ca.append(a);cb.append(b);na.append(nn);nb.append(n);print('plane',float(y),int((a<.12).sum()),int((b<.12).sum()),round(time.time()-t,1),flush=True)
ca=np.array(ca);cb=np.array(cb);ya=ca.argmin(0);yb=cb.argmin(0);ma=np.take_along_axis(ca,ya[None],0)[0];mb=np.take_along_axis(cb,yb[None],0)[0];both=(ca+cb)*.5;bi=both.argmin(0);best=np.take_along_axis(both,bi[None],0)[0]
# Require clear discriminative height evidence in both disjoint groups.
for d in [-2,-1,0,1,2]:np.put_along_axis(both,np.clip(bi+d,0,len(Y)-1)[None],np.inf,axis=0)
margin=np.min(both,0)-best
ok=eligible&(abs(ya-yb)<=2)&(ma<.10)&(mb<.10)&(best<.090)&(margin>.006)&(bi>0)&(bi<len(Y)-1)
V[:,:,1]=Y[bi];vals=[sample(V,i)for i in A+B];RGB=np.array([v[0]for v in vals]);LAB=np.array([v[1]for v in vals]);counts=np.array([(LAB==x).sum(0)for x in [0,1,9]]);sem=np.array([0,1,9],'u1')[counts.argmax(0)];n=counts.max(0);ok&=n>=4
sel=(LAB==sem[None]);color=np.sum(RGB*sel[...,None],axis=0)/np.maximum(sel.sum(0)[...,None],1);dev=np.mean(abs(RGB-color[None]),axis=-1);agree=np.sum(sel&(dev<.10),axis=0);ok&=agree>=4
# Require small coherent connected patches; do not fill missing cells.
F=[];vid=np.arange(X.size).reshape(shape);height=Y[bi]
for r in range(shape[0]-1):
 for c in range(shape[1]-1):
  for ij in [((r,c),(r+1,c),(r,c+1)),((r+1,c),(r+1,c+1),(r,c+1))]:
   if not all(ok[a]for a in ij):continue
   yy=[height[a]for a in ij];ll=[int(sem[a])for a in ij]
   if max(yy)-min(yy)>.401 or len(set(ll))!=1:continue
   F.append([vid[a]for a in ij])
F=np.array(F,'i4').reshape(-1,3);vv=np.unique(F) if len(F) else np.array([],'i4');idx=np.full(X.size,-1,'i4');idx[vv]=np.arange(len(vv))
np.savez_compressed(D/'lower-surface-private.npz',vertices=V.reshape(-1,3)[vv],triangles=idx[F],rgb=color.reshape(-1,3)[vv],label=sem.ravel()[vv],cameraAgree=agree.ravel()[vv])
np.savez_compressed(D/'plane-evidence-private.npz',X=X,Z=Z,height=height,eligible=eligible,valid=ok,sem=sem,color=color,margin=margin,groupA=Y[ya],groupB=Y[yb])
area=len(F)*step*step/2
rep={'gridStepM':step,'heightHypotheses':len(Y),'trainingReferenceGroups':[len(A),len(B)],'eligibleGridCells':int(eligible.sum()),'acceptedCrossGroupCells':int(ok.sum()),'semanticCells':{str(x):int((ok&(sem==x)).sum())for x in [0,1,9]},'meshVertices':len(vv),'meshTriangles':len(F),'planarMeshAreaM2':area,'surfaceYQuantiles':np.percentile(V.reshape(-1,3)[vv,1],[0,10,50,90,100]).tolist()if len(vv)else [],'limits':'Two disjoint training-camera groups, not appearance reserve; noisy, partial geometry, 0.4m grid. Source semantic class9 terrain not necessarily grass. Small triangulated patches only; no inferred surface in missing areas, no route or survey certification.'}
(D/'lower-ground-1599-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
