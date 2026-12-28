"""Test a candidate geographic association, not a confirmed building ID.
Official architectural award description specifies a 180m stacked-block
office tower at Life Hub @ Bund Central; test ONLY lower shoulder hypothesis, public map site is candidate
bounding polygon. Fit only training skyline observations, evaluate reserved
roof markers. Reject if source projection and authoritative height conflict.
Sources: https://www.chi-athenaeum.org/international-architecture-award-winners-2026/2026/07/31/life-hub-bund-central-shanghai-china-2024/
https://zjw.sh.gov.cn/gzdt/20250625/52a1e6337a9f483280ba0fc1b6382010.html
© OpenStreetMap contributors ODbL 1.0."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));marks={int(i):v for i,v in Q['marks'].items()};off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()}
S=json.load(open(R/'west-lower-roof-shoulder-marks-private.json'));tr=[int(i)for i,q in S.items()if q['part']=='training'];rv=[int(i)for i,q in S.items()if q['part']=='reserve']
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  z=meta[str(x['id'])];G.append(z.get('computed_geometry',z.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
P=None
for f in ['northern-missing-skyline-public-osm-2026-12-28.xml','mid-bund-bank-public-osm-2026-12-28.xml','west-backdrop-public-osm-2026-12-28.xml']:
 root=ET.parse(R/f).getroot();nd={int(n.get('id')):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')}
 w=next((x for x in root.findall('way')if x.get('id')=='730659325'),None)
 if w is not None:
  P=(np.array([nd[int(n.get('ref'))]for n in w.findall('nd')])-center)*scale-O;P=P[:-1]if np.linalg.norm(P[0]-P[-1])<.01 else P;break
assert P is not None;cent=P.mean(0)
def signed_dist(pts,P):
 A=P;B=np.roll(P,-1,axis=0);v=B-A;den=np.maximum(np.sum(v*v,-1),1.e-8);p=pts[:,None,:];t=np.clip(np.sum((p-A)*v,-1)/den,0,1);closest=A+t[...,None]*v;d=np.linalg.norm(closest-p,axis=-1).min(-1)
 y=pts[:,1,None];x=pts[:,0,None];mask=(A[:,1]>y)!=(B[:,1]>y);den0=B[:,1]-A[:,1];den0=np.where(abs(den0)<1.e-12,1.e-12,den0);cross=x<(B[:,0]-A[:,0])*(y-A[:,1])/den0+A[:,0];inside=(np.count_nonzero(mask&cross,axis=-1)%2)==1
 return np.where(inside,d,-d)
def box(p):
 x,y,h,w,l,a=p;ca,sa=np.cos(a),np.sin(a);xy=np.array([[-w/2,-l/2],[w/2,-l/2],[w/2,l/2],[-w/2,l/2]])@np.array([[ca,sa],[-sa,ca]])+[x,y];return xy,np.c_[xy[:,0],np.full(4,h),-xy[:,1]]
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]+off[i];d=corr[i];w=(d['xMagnolia']-uv[:,0])/(d['xMagnolia']-d['xClock']);uv+=w[:,None]*[d['relativeDx'],d['relativeDy']];return uv
def residual(p,rows):
 xy,V=box(p);rr=[]
 for i in rows:
  uv=project(i,V);rr.extend(np.array([uv[:,0].min(),uv[:,0].max(),uv[:,1].min()])-S[str(i)]['mark'])
 return np.array(rr)
def per(p):
 xy,_=box(p);return signed_dist(np.vstack([xy,(xy+np.roll(xy,-1,axis=0))/2,xy.mean(0)]),P)
def cost(p,fixed):
 d=per(p);return np.r_[residual(p,tr),np.maximum(1.-d,0)*5.,(p[3:5]-[50,48])/24, max(0.,p[1]-cent[1])*0.05, (p[2]-176.6)/(1.5 if fixed else 65.)]
out=[]
for fixed in (True,False):
 lo=[P.min(0)[0],P.min(0)[1],173.6 if fixed else 140,18,18,-np.pi/2];hi=[P.max(0)[0],P.max(0)[1],179.6 if fixed else 300,85,85,np.pi/2];sol=[]
 for x in np.linspace(P.min(0)[0]+42,P.max(0)[0]-42,3):
  for y in np.linspace(P.min(0)[1]+40,cent[1]+15,2):
   for rot in [-.7,.0,.7]:
    p0=np.clip([x,y,176.6 if fixed else 240,50,48,rot],lo,hi);sol.append(least_squares(lambda p:cost(p,fixed),p0,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=120))
 valid=[s for s in sol if per(s.x).min()>-.01]
 if not valid:continue
 o=min(valid,key=lambda s:np.linalg.norm(s.fun));xy,V=box(o.x);e=abs(residual(o.x,tr));rr=abs(residual(o.x,rv))
 report=dict(authoritativeHeightConstraint=fixed,trainingCount=len(tr),reserveCount=len(rv),trainingMedianPx=float(np.median(e)),trainingWorstPx=float(e.max()),reserveMedianPx=float(np.median(rr)),reserveWorstPx=float(rr.max()),roofHeightScene=float(o.x[2]),publicOSMWay=730659325,parameters=o.x.tolist(),footprint=xy.tolist(),perimeterMinimumInsideM=float(per(o.x).min()))
 out.append(report);print({k:v for k,v in report.items()if k not in ('parameters','footprint')},flush=True)
(R/'western-lifehub-lower-shoulder-association-private.json').write_text(json.dumps(out,indent=2))

