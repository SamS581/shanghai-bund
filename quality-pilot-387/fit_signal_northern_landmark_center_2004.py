"""Known Shanghai Landmark Center twin towers: official architect description
and published 147 m height; actual public mapped site parcel and source roof
silhouettes. Individual footprints inferred within site, not surveyed.
Aedas https://www.aedas.com/en/project/shanghai-landmark-center/
CTBUH https://www.skyscrapercenter.com/complex/4557
© OpenStreetMap contributors ODbL 1.0."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'northern-west-backdrop-mapsearch-fit-private.json'));marks={int(i):v for i,v in D['marks'].items()};train=[i for i in marks if cs[i]['part']=='training'];reserve=[i for i in marks if cs[i]['part']=='reserve']
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0);root=ET.parse(R/'northern-missing-skyline-public-osm-2026-12-28.xml').getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')};w=next(w for w in root.findall('way')if w.get('id')=='744529828');P=(np.array([nd[r.get('ref')]for r in w.findall('nd')])-center)*scale-O;P=P[:-1]if np.linalg.norm(P[0]-P[-1])<.01 else P;cent=P.mean(0)
# Fixed public 147 m above prior scene datum -3.4, allow ±3 m source fit.
# Architecture description places two towers south of the site.
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]+off[i]
def signed_dist(pts,P):
 A=P;B=np.roll(P,-1,axis=0);v=B-A;den=np.maximum(np.sum(v*v,-1),1.e-8);p=pts[:,None,:];t=np.clip(np.sum((p-A)*v,-1)/den,0,1);closest=A+t[...,None]*v;d=np.linalg.norm(closest-p,axis=-1).min(-1)
 y=pts[:,1,None];x=pts[:,0,None];mask=(A[:,1]>y)!=(B[:,1]>y);den0=B[:,1]-A[:,1];den0=np.where(abs(den0)<1.e-12,1.e-12,den0);cross=x<(B[:,0]-A[:,0])*(y-A[:,1])/den0+A[:,0];inside=(np.count_nonzero(mask&cross,axis=-1)%2)==1
 return np.where(inside,d,-d)
# The real source has subtly rounded facade corners; a rounded rectangle
# preserves a clean tower shape without inventing full unseen facade detail.
def rectangle(x,y,w,d,angle):
 a=np.linspace(0,2*np.pi,32,endpoint=False);t=.35;u=w/2*np.sign(np.cos(a))*np.abs(np.cos(a))**t;v=d/2*np.sign(np.sin(a))*np.abs(np.sin(a))**t
 ca,sa=np.cos(angle),np.sin(angle);return np.c_[x+ca*u-sa*v,y+sa*u+ca*v]
def roof(p):
 x,y,h,w,d,a=p;xy=rectangle(x,y,w,d,a);return xy,np.c_[xy[:,0],np.full(len(xy),h),-xy[:,1]]
def pred(i,p):
 xy,V=roof(p);uv=project(i,V);return np.array([uv[:,0].min(),uv[:,0].max(),uv[:,1].min()])
def residual(p,rows,k):return np.concatenate([pred(i,p)-marks[i][k]for i in rows])
def perimeter(p):
 xy,_=roof(p);return signed_dist(np.vstack([xy,(xy+np.roll(xy,-1,axis=0))/2,xy.mean(0)]),P)
def cost(p,k):
 sd=perimeter(p);return np.r_[residual(p,train,k),np.maximum(1.-sd,0)*5.,(p[2]-143.6)/1.5,(p[3:5]-[42,35])/15,max(0,p[1]-cent[1])*0.05]
lo=[P.min(0)[0],P.min(0)[1],140.6,18,18,-np.pi/2];hi=[P.max(0)[0],P.max(0)[1],146.6,75,65,np.pi/2];out=[]
for k in [2,3]:
 sol=[]
 for xx in np.linspace(P.min(0)[0]+35,P.max(0)[0]-35,3):
  for yy in np.linspace(P.min(0)[1]+35,cent[1]+20,2):
   for a in [-.8,.0,.8]:
    p0=np.clip([xx,yy,143.6,42,35,a],lo,hi);sol.append(least_squares(lambda p:cost(p,k),p0,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=160))
 feasible=[o for o in sol if perimeter(o.x).min()>-.01]
 if not feasible:continue
 o=min(feasible,key=lambda o:np.linalg.norm(o.fun));xy,V=roof(o.x);e=abs(residual(o.x,train,k));rr=abs(residual(o.x,reserve,k))
 out.append(dict(target=k,publicOSMWay=744529828,publicName='Shanghai Landmark Center candidate',mappedParcel=P.tolist(),baseWithoutClosingVertex=xy.tolist(),roofXY=xy.tolist(),height=float(o.x[2]),params=o.x.tolist(),trainingMedianPx=float(np.median(e)),trainingWorstPx=float(e.max()),reserveMedianPx=float(np.median(rr)),reserveWorstPx=float(rr.max()),perimeterMinimumInsideM=float(perimeter(o.x).min())))
 print(k,'train median',np.median(e),'reserve',np.median(rr),'worst',rr.max(),'params',o.x,flush=True)
if len(out)==2:
 a,b=[np.array(t['baseWithoutClosingVertex'])for t in out];inside=np.any(signed_dist(a,b)>0)or np.any(signed_dist(b,a)>0);gap=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1).min();print('footprints overlap',inside,'minimum vertex separation',float(gap))
(R/'northern-landmark-center-fit-private.json').write_text(json.dumps(out,indent=2))
