"""Triangulate persistent warm bright cores from multiview training photos.
Candidate locations can include illuminated windows and street lamps; no
classification or power claimed solely from brightness. Require geometric
consistency, no held-out image used for fitting."""
import numpy as np,json,itertools
from scipy.ndimage import label,center_of_mass
from scipy.spatial import cKDTree
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.load(open(R/'original-corridor-third-light-reference-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
data=[]
for q in C:
 i=q['row'];assert q['part']=='train';im=np.array(Image.open(R/f'original-corridor-third-west-{i}-train-source-private.jpg').convert('RGB'),float)/255;y,x=np.indices(im.shape[:2]);m=(im[:,:,0]>.88)&(im[:,:,1]>.69)&(im[:,:,0]-im[:,:,2]>.10)&(y>72)&(y<270)
 lab,n=label(m);cnt=np.bincount(lab.ravel());good=np.flatnonzero((cnt>=2)&(cnt<=90));good=good[good!=0];yx=np.array(center_of_mass(m,lab,good));px=yx[:,::-1];dc=np.c_[(px-np.asarray(q['principal']))/q['focalPx'],np.ones(len(px))]@np.asarray(q['cameraFrame'])@B.T;dc/=np.linalg.norm(dc,axis=1,keepdims=True);o=B@np.array(q['cameraLocalM']);data.append((q,o,px,dc,cKDTree(px)))
def project(w,q,o):
 v=(w-o)@B@np.asarray(q['cameraFrame']).T;return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2],v[2]
def support(w,tol=3.2):
 res=[]
 for j,(q,o,px,d,kd)in enumerate(data):
  uv,z=project(w,q,o)
  if z<10 or z>95:continue
  dist,ii=kd.query(uv)
  if dist<tol:res.append((j,int(ii),float(dist)))
 return res
def fit(s):
 rr=np.array([data[j][3][k]for j,k,_ in s]);o=np.array([data[j][1]for j,k,_ in s]);A=np.eye(3)[None]-rr[:,:,None]*rr[:,None,:];return np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,o))
cand=[]
for j,k in ((0,4),(0,6),(1,5),(2,6),(3,7),(1,7)):
 _,a,_,da,_=data[j];_,b,_,db,_=data[k];v=b-a;dot=da@db.T;den=1-dot**2;av=da@v;bv=db@v;ta=(av[:,None]-dot*bv[None,:])/np.maximum(den,1e-6);tb=(dot*av[:,None]-bv[None,:])/np.maximum(den,1e-6);pa=a+ta[...,None]*da[:,None,:];pb=b+tb[...,None]*db[None,:,:];mid=(pa+pb)*.5
 good=(den>.01)&(ta>13)&(tb>13)&(ta<85)&(tb<85)&(np.linalg.norm(pa-pb,axis=-1)<.40)&(mid[...,0]<1)&(mid[...,2]>-.8)&(mid[...,2]<7.5)
 for w in mid[good]:
  s=support(w)
  if len(s)<4:continue
  w=fit(s);s=support(w,2.7)
  if len(s)<4:continue
  w=fit(s);s=support(w,2.7)
  if len(s)<4:continue
  errs=[q[2]for q in s];lo=[]
  if np.median(errs)>1.5:continue
  for t in range(len(s)):
   w0=fit(s[:t]+s[t+1:]);jj,ii,_=s[t];q,o,px,rr,kd=data[jj];uv,z=project(w0,q,o);lo.append(float(np.linalg.norm(uv-px[ii])))
  if np.median(lo)>2.6 or max(lo)>8:continue
  cand.append((w,s,errs,lo))
out=[]
for w,s,e,l in sorted(cand,key=lambda a:(-len(a[1]),np.median(a[2]),np.median(a[3]))):
 if any(np.linalg.norm(w-np.array(q['positionWorld']))<.65 for q in out):continue
 out.append(dict(positionWorld=w.tolist(),supportViews=len(s),trainingRows=[data[j][0]['row']for j,_,_ in s],trainingPx=[data[j][2][i].tolist()for j,i,_ in s],medianPx=float(np.median(e)),leaveOneMedianPx=float(np.median(l)),leaveOneMaxPx=float(max(l))))
(R/'original-corridor-third-street-light-cores-private.json').write_text(json.dumps(out,indent=2))
print('candidate bright stationary cores',len(out),'4+ train views, median reproj',np.median([q['medianPx']for q in out])if out else None)
sheet=Image.new('RGB',(900,900))
for j,(q,o,px,d,kd) in enumerate(data):
 im=Image.open(R/f'original-corridor-third-west-{q["row"]}-train-source-private.jpg').resize((450,225));dr=ImageDraw.Draw(im)
 for k,c in enumerate(out):
  if q['row'] not in c['trainingRows']:continue
  u,v=np.array(c['trainingPx'][c['trainingRows'].index(q['row'])])*.5;dr.ellipse((u-3,v-3,u+3,v+3),outline='cyan',width=1);dr.text((u+3,v-11),str(k),fill='cyan')
 sheet.paste(im,(450*(j%2),225*(j//2)))
sheet.save(R/'original-corridor-third-street-light-cores-training-review-private.jpg',quality=92)
