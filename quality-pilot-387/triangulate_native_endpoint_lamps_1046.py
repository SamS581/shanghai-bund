"""Calibrated native endpoint lamp candidates; retain feature identity through
inspection, not merely low reprojection residual. No holdouts used in fitting."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter,label,center_of_mass
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;src=p/'endpoint-native-1044';d=src
M=json.load(open(p/'endpoint-map-1039/endpoint-map-1039-public.json'))
views=json.load(open(src/'views-1044-private.json'))
def blobs(I):
 A=np.asarray(I,dtype='f4')/255;L=A@np.array([.2126,.7152,.0722]);g=L-gaussian_filter(L,4.5)
 # Native crops: warm white center, saturation threshold suppresses blue sky.
 mask=(L>.78)&(A[:,:,0]>.83)&(A[:,:,1]>.75)&(A[:,:,2]>.45)&(A[:,:,0]>A[:,:,2]-.02)&(g>.035)
 mask[:250]=0;mask[520:]=0
 cc,n=label(mask);ids=np.arange(1,n+1);sz=np.bincount(cc.ravel())[1:];ids=ids[(sz>=3)&(sz<=1800)]
 cent=center_of_mass(np.maximum(g,.001),cc,ids);return np.array([[x,y] for y,x in cent if np.isfinite(x)],dtype='f4')
def project(P,q):
 v=(np.atleast_2d(P)-q['C'])@q['R'].T;return v[:,:2]/np.maximum(v[:,2,None],.001)*q['F']+np.array([700,425]),v[:,2]
def fit(obs,seed):
 def fun(w):return np.concatenate([project(w,q)[0][0]-uv for q,uv in obs])
 sol=least_squares(fun,seed,loss='soft_l1',f_scale=1.5,max_nfev=40)
 return sol.x,np.linalg.norm(fun(sol.x).reshape(-1,2),axis=1)
for q in views:
 q['C']=np.asarray(q['C']);q['R']=np.asarray(q['R']);q['I']=Image.open(src/(q['name']+'-private.jpg')).convert('RGB')
 if q['role']=='train':q['blobs']=blobs(q['I']);q['tree']=cKDTree(q['blobs'])
records=[]
for heading in ['north','south']:
 V=[q for q in views if q['heading']==heading and q['role']=='train']
 st=sorted([q for q in M['visualOnlyStations'] if q['direction']==heading],key=lambda q:q['stationM'])
 zz=np.array([q['stationM'] for q in st]);xx=np.array([q['mappedWaterEdgeX'] for q in st]);off=-6.6 if heading=='north' else 1.8
 zr=np.arange(max(zz[0],-295),min(zz[-1],380),.25)
 X,Z,Y=np.meshgrid(np.arange(-5,5.1,.25),zr,np.arange(.9,3.01,.15),indexing='ij');P=np.stack([np.interp(Z,zz,xx)+off+X,Y,Z],-1).reshape(-1,3)
 idxs=[];errs=[]
 for q in V:
  uv,dep=project(P,q);e,ii=q['tree'].query(uv);e=np.where((dep>9)&(uv[:,0]>=0)&(uv[:,0]<1400)&(uv[:,1]>=250)&(uv[:,1]<520),e,1.e4);idxs.append(ii);errs.append(e)
 err=np.stack(errs);inds=np.stack(idxs);cnt=(err<4.25).sum(0);score=np.sort(err,axis=0)[:4].mean(0);idx=np.flatnonzero((cnt>=4)&(score<3.0));idx=sorted(idx,key=lambda k:(-cnt[k],score[k]))
 used=set();fits=[]
 for k in idx[:10000]:
  sig=tuple((i,int(inds[i,k])) for i in range(len(V)) if err[i,k]<4.25)
  if sig in used:continue
  used.add(sig);obs=[(V[i],V[i]['blobs'][j]) for i,j in sig]
  baseline=float(np.ptp([q['C'][2] for q,_ in obs]))
  if baseline<20:continue
  w,e=fit(obs,P[k]);g=e<4
  if g.sum()<4:continue
  if not g.all():obs=[o for o,m in zip(obs,g) if m];w,e=fit(obs,w)
  mx=float(np.interp(w[2],zz,xx))
  if not(zz.min()<=w[2]<=zz.max() and .65<=w[1]<=3.3 and abs(w[0]-mx-off)<=5.5 and np.median(e)<2.5 and e.max()<4.1):continue
  fits.append({'heading':heading,'worldM':w.tolist(),'viewCount':len(obs),'cameraBaselineM':baseline,'medianReprojectionPx':float(np.median(e)),'maxReprojectionPx':float(e.max()),'offsetFromBankM':float(w[0]-mx),'observations':{q['name']:uv.tolist() for q,uv in obs}})
 kept=[]
 for r in sorted(fits,key=lambda x:(-x['viewCount'],x['medianReprojectionPx'])):
  if any(abs(r['worldM'][2]-a['worldM'][2])<3 for a in kept):continue
  kept.append(r)
 kept.sort(key=lambda a:a['worldM'][2]);records.extend(kept)
 print(heading,'detections',[len(q['blobs']) for q in V],'fits',len(fits),'kept',len(kept),flush=True)
# Build patch contact sheets. Reserve view projected positions only, no detection or fit.
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',15)
for heading in ['north','south']:
 rec=[r for r in records if r['heading']==heading];vv=[q for q in views if q['heading']==heading]
 if not rec:continue
 grid=Image.new('RGB',(9*126,104*len(rec)),'#222');dr=ImageDraw.Draw(grid)
 for i,r in enumerate(rec):
  for j,q in enumerate(vv):
   uv,dep=project(r['worldM'],q);u,v=uv[0]
   if not(0<u<1400 and 0<v<850 and dep[0]>0):continue
   crop=q['I'].crop((int(u)-55,int(v)-36,int(u)+55,int(v)+46));dc=ImageDraw.Draw(crop);dc.ellipse((51,32,59,40),outline='cyan',width=1)
   grid.paste(crop,(j*126,i*104));dr.text((j*126,i*104+82),f'{q["role"][0]} {q["C"][2]:.0f}',font=font,fill='white')
  dr.text((1,i*104+2),f'{i}: z{r["worldM"][2]:.1f}',font=font,fill='yellow',stroke_width=2,stroke_fill='black')
 grid.save(d/(heading+'-lamp-candidates-1046-private.jpg'),quality=94)
(d/'lamp-candidates-1046-private.json').write_text(json.dumps(records,indent=2))
