"""Attempt separate calibration of licensed 2013 native close photograph.
Three measured 2026 world controls plus historical crown silhouette,
camera eye height/focal bounds. Reserved silhouette rows and control errors
must hold up before any material projection. This is not a contemporary
camera survey; reject if fit is inconsistent."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387/south-finance-981');d=p/'commons-995'
S=json.load(open(p/'crown-profile-983-public.json'));fit=json.load(open(p/'fit-982-public.json'))
im=Image.open(d/'dusk-2013-daniel-case.jpg').convert('RGB');I=np.asarray(im,dtype='f4');H,W=I.shape[:2]
world=np.array([fit['results'][k]['worldM'] for k in ['crownBulb','leftBodyParapet','rightBodyParapet']])
# Manually identified bulb center, left rounded parapet outer edge,
# right parapet wall/roof edge in historical full image (native pixels).
obs=np.array([[1689,610],[1389,1004],[1915,1035]],float)
# Extract conservative rowwise silhouette of crown between bulb and body.
ys=np.arange(650,970,8);edges=[]
for y in ys:
 # Source sky strips avoid tower, estimate local sky chroma.
 c0=np.median(I[y-2:y+3,1220:1350].reshape(-1,3),axis=0);c1=np.median(I[y-2:y+3,2050:2180].reshape(-1,3),axis=0)
 u=np.arange(1380,1990);bg=c0+(c1-c0)*((u-1285)/830)[:,None];a=I[y-2:y+3,u,:].mean(0);good=np.linalg.norm(a-bg,axis=-1)>35
 good=cv2.morphologyEx(good[None,:].astype('u1'),cv2.MORPH_CLOSE,np.ones((1,9),'u1'))[0]>0
 i=np.argmin(abs(u-1689))
 if not good[i]:continue
 l=i;r=i
 while l>0 and good[l-1]:l-=1
 while r+1<len(good) and good[r+1]:r+=1
 if l==0 or r==len(good)-1 or r-l<12:continue
 edges.append([y,float(u[l]),float(u[r])])
edges=np.array(edges);assert len(edges)>20
# 983 profile points used for projected silhouette envelope, physically
# shared and based only on separate native 2026 training source.
C0=np.array(S['crownCenterXZ']);A=np.array(S['frontAxisXZ']);B=np.array(S['inwardAxisXZ'])
profile=np.array([(q['y'],q['radius']) for q in S['profile']]);ang=np.linspace(0,2*np.pi,128,endpoint=False);cc=np.sign(np.cos(ang))*np.abs(np.cos(ang))**.66;ss=np.sign(np.sin(ang))*np.abs(np.sin(ang))**.66
ring=[]
for y,r in profile:
 xz=C0+r*(cc[:,None]*A+ss[:,None]*B);ring.append(np.c_[xz[:,0],np.full(len(xz),y),xz[:,1]])
ring=np.array(ring)
# R world coordinates. Camera target toward measured physical tower; free
# yaw/pitch adjustment relative that orientation and small roll.
def setup(z):
 C=np.array(z[:3]);tow=np.array([172.86,56,630.78])-C;tow/=np.linalg.norm(tow);rr=np.cross(tow,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(tow,rr);R0=np.stack([rr,dd,tow]);rot=cv2.Rodrigues(np.array(z[3:6],float))[0]@R0;F=z[6];return C,rot,F
def project(P,z):
 C,R,F=setup(z);v=(np.asarray(P)-C)@R.T;return v[...,:2]/np.maximum(v[...,2,None],.01)*F+[W/2-.5,H/2-.5]
def bounds(z,Y):
 q=project(ring,z);li=np.argmin(q[:,:,0],axis=1);ri=np.argmax(q[:,:,0],axis=1);l=q[np.arange(len(q)),li];r=q[np.arange(len(q)),ri];il=np.argsort(l[:,1]);ir=np.argsort(r[:,1])
 return np.c_[np.interp(Y,l[il,1],l[il,0]),np.interp(Y,r[ir,1],r[ir,0])]
train=np.arange(len(edges))%4!=0;test=~train
def res(z):
 cp=(project(world,z)-obs).ravel();b=(bounds(z,edges[train,0])-edges[train,1:]).ravel()
 # Broad plausible focal 35-mm equivalence, handheld eye elevation.
 return np.r_[cp,b*.55,(z[1]+.35)*6,(z[6]-3300)/350.]
lo=[10,-1.5,280,-.45,-.45,-.20,1700];hi=[215,6,560,.45,.45,.20,6000]
starts=[[100,-.35,370,0,0,0,3300],[120,-.35,420,0,0,0,3000],[80,1,330,0,0,0,3800]]
sol=min((least_squares(res,x,bounds=(lo,hi),loss='soft_l1',f_scale=9.,max_nfev=700) for x in starts),key=lambda x:np.sum(res(x.x)**2));z=sol.x;pred=project(world,z);err=np.linalg.norm(pred-obs,axis=1);be=abs(bounds(z,edges[:,0])-edges[:,1:])
C,R,F=setup(z);accepted=bool(np.median(err)<12 and np.median(be[test])<15 and np.max(be[test])<45 and lo[1]+.05<C[1]<hi[1]-.05)
draw=ImageDraw.Draw(im)
for x,y in obs:draw.ellipse((x-7,y-7,x+7,y+7),outline='yellow',width=3)
for x,y in pred:draw.line((x-11,y,x+11,y),fill='lime',width=3);draw.line((x,y-11,x,y+11),fill='lime',width=3)
# Plot reserved silhouette rows in cyan and modeled profile in magenta.
e=bounds(z,edges[:,0])
for j,(y,l,r) in enumerate(edges):
 c='cyan' if test[j] else 'green';draw.ellipse((l-3,y-3,l+3,y+3),fill=c);draw.ellipse((r-3,y-3,r+3,y+3),fill=c)
 for x in e[j]:draw.ellipse((x-3,y-3,x+3,y+3),fill='magenta')
im.crop((1300,400,2050,1250)).save(d/'historical-camera-1006-overlay-private.jpg',quality=95)
rep={'cameraWorldM':C.tolist(),'R':R.tolist(),'focalPx':float(F),'controlErrorsPx':err.tolist(),'heldoutSilhouetteMedianPx':float(np.median(be[test])),'heldoutSilhouetteMaxPx':float(np.max(be[test])),'trainingSilhouetteMedianPx':float(np.median(be[train])),'accepted':accepted,'limits':'Historical 2013 close source camera, estimated from approximate physical model and manual controls. Held-out silhouette rows in same photograph, not independent camera. Do not claim exact facade calibration or transfer if rejected.'};(d/'camera-1006-public.json').write_text(json.dumps(rep,indent=2));print(rep)
