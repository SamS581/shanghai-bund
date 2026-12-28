"""Detect rounded shrub centers in direct landward training cuts using dark
green mask thickness peaks, triangulate distinct multi-camera tracks, reject
repeated-row ambiguity and unreasonable plant height. Source-only; no reserves."""
import cv2,numpy as np,json,itertools
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];G=np.load(R/'northern-lawn-landward-support-private.npz');F,N,base=G['F'],G['N'],G['base'];h=float(G['height']);marks={};rad={}
for i in Q['training']:
 i=int(i);im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'))[...,::-1];a=im.astype(np.float32)/255;r,g,b=a.transpose(2,0,1);l=a@np.array([.2126,.7152,.0722]);H,W=l.shape;y,x=np.indices(l.shape);m=(y>=H*.425)&(y<=H*.535)&(g>r*.90)&(g>b*1.16)&(l<.18)&(l>.009)&(g-b>.018)
 m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8));dt=cv2.distanceTransform(m,cv2.DIST_L2,5);prof=gaussian_filter1d(dt.max(0),8);p,_=find_peaks(prof,distance=85,prominence=3,height=12);marks[i]=np.array([(x,int(np.argmax(dt[:,x])))for x in p],float);rad[i]=np.array([dt[int(y),int(x)] for x,y in marks[i]])
dirs={i:np.c_[(p-K[:2,2])/K[0,0],np.ones(len(p))]@A for i,p in marks.items()}
for i,d in dirs.items():dirs[i]=d/np.linalg.norm(d,axis=1)[:,None]
def project(p,i):
 v=(p-C[i])@A.T
 return v[:2]/v[2]*K[0,0]+K[:2,2] if v[2]>0 else np.array([1e9,1e9])
def plausible(p):
 t=(p[[0,2]]-base)@F;n=(p[[0,2]]-base)@N;return -40<t<40 and 7<n<15 and .13<p[1]-h<1.25
def refit(matches):
 M=np.zeros((3,3));v=np.zeros(3)
 for i,j in matches:
  d=dirs[i][j];B=np.eye(3)-np.outer(d,d);M+=B;v+=B@C[i]
 return np.linalg.solve(M,v)
def associations(p):
 out=[]
 for i,v in marks.items():
  e=np.linalg.norm(v-project(p,i),axis=1);j=int(np.argmin(e))
  if e[j]<15:out.append((i,j))
 return out
cand=[]
for i,k in itertools.combinations(marks,2):
 for j,d in enumerate(dirs[i]):
  for l,e in enumerate(dirs[k]):
   if np.linalg.norm(np.cross(d,e))<.055:continue
   t,u=np.linalg.lstsq(np.stack([d,-e],axis=1),C[k]-C[i],rcond=None)[0]
   if not(2<t<65 and 2<u<65):continue
   a=C[i]+t*d;b=C[k]+u*e;p=(a+b)/2
   if np.linalg.norm(a-b)>.28 or not plausible(p):continue
   m=associations(p)
   if len(m)<3:continue
   for _ in range(2):
    p=refit(m);m=associations(p)
    if len(m)<3:break
   if len(m)<3 or not plausible(p):continue
   errors=[float(np.linalg.norm(marks[r][j]-project(p,r)))for r,j in m]
   if np.median(errors)>10:continue
   cand.append((len(m),float(np.median(errors)),p,m,errors))
cand.sort(key=lambda x:(-x[0],x[1]));used=set();tracks=[]
for n,e,p,m,errors in cand:
 if any(k in used for k in m) or any(np.linalg.norm(np.array(x['point'])-p)<.70 for x in tracks):continue
 radii=[float(rad[i][j]*np.linalg.norm(p-C[i])/K[0,0])for i,j in m]
 used.update(m);tracks.append({'point':p.tolist(),'views':n,'medianPixelError':e,'matches':m,'errors':errors,'heightAboveExistingTurfM':float(p[1]-h),'medianInradiusM':float(np.median(radii)),'nearestObservedGrassM':float(np.min(np.linalg.norm(G['points'][:,[0,2]]-p[[0,2]],axis=1)))})
pub={'limits':'Distinct direct landward source shrub mask peaks, multi-ray triangulation; repeated shrub ambiguity, inferred shape, not surveyed root.','trainingMarks':sum(len(x)for x in marks.values()),'candidateAssociations':len(cand),'uniqueTracks':len(tracks),'viewsPerTrack':[r['views']for r in tracks],'medianErrorPx':[r['medianPixelError']for r in tracks],'heightAboveExistingTurfM':[r['heightAboveExistingTurfM']for r in tracks],'nearestObservedGrassM':[r['nearestObservedGrassM']for r in tracks]}
(R/'northern-landward-shrub-tracks-private.json').write_text(json.dumps({'tracks':tracks,'marks':{str(i):v.tolist()for i,v in marks.items()}},indent=2));(R/'northern-landward-shrub-tracks-public.json').write_text(json.dumps(pub,indent=2));print(pub)
