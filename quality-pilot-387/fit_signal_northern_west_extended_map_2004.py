"""Fit publicly mapped roof volumes using a larger 16-view training set and
eight wholly separate source roof observations. Strict footprint containment
is enforced. Uncertain geographic association remains explicitly provisional.
No actual source images or scene coordinates embedded in repository code.
© OpenStreetMap contributors ODbL 1.0."""
import numpy as np,json,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};D=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));marks={int(i):v for i,v in D['marks'].items()};off={int(i):np.array(v) for i,v in D['independentAnchorOffsets'].items()}
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0);ways={}
for f in ['northern-missing-skyline-public-osm-2026-12-28.xml','mid-bund-bank-public-osm-2026-12-28.xml','west-backdrop-public-osm-2026-12-28.xml']:
 root=ET.parse(R/f).getroot();nd={int(n.get('id')):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')}
 for w in root.findall('way'):
  id=int(w.get('id'));tags={t.get('k'):t.get('v')for t in w.findall('tag')};nodes=[int(n.get('ref'))for n in w.findall('nd')]
  if tags.get('building') in (None,'retail','school','church','hospital','shed','service','garages') or len(nodes)<4 or not all(n in nd for n in nodes):continue
  p=(np.array([nd[n]for n in nodes])-center)*scale-O
  if np.linalg.norm(p[0]-p[-1])<.01:p=p[:-1]
  if len(p)<3 or np.ptp(p,axis=0).max()>180 or np.ptp(p,axis=0).max()<8:continue
  ways[id]=(p,tags)
def signed_dist(pts,P):
 A=P;B=np.roll(P,-1,axis=0);v=B-A;den=np.maximum(np.sum(v*v,-1),1.e-8);p=pts[:,None,:];t=np.clip(np.sum((p-A)*v,-1)/den,0,1);closest=A+t[...,None]*v;d=np.linalg.norm(closest-p,axis=-1).min(-1)
 y=pts[:,1,None];x=pts[:,0,None];mask=(A[:,1]>y)!=(B[:,1]>y);den0=B[:,1]-A[:,1];den0=np.where(abs(den0)<1.e-12,1.e-12,den0);cross=x<(B[:,0]-A[:,0])*(y-A[:,1])/den0+A[:,0];inside=(np.count_nonzero(mask&cross,axis=-1)%2)==1
 return np.where(inside,d,-d)
def group(rows,k):
 return (C[rows],np.array([cs[i]['cameraFrame'] for i in rows]),np.array([cs[i]['principal'] for i in rows])+np.array([off[i] for i in rows]),np.array([cs[i]['focalPx'] for i in rows]),np.array([marks[i][k]for i in rows]))
def project(P,g):
 c,A,principal,f,obs=g;v=np.einsum('rnj,rkj->rnk',P[None,:,:]-c[:,None,:],A)
 return principal[:,None,:]+f[:,None,None]*v[:,:,:2]/v[:,:,2,None]
def stat(v,g):
 return np.c_[v[:,:,0].min(1),v[:,:,0].max(1),v[:,:,1].min(1)]-g[-1]
out=[]
for k in range(4):
 tr=[i for i in marks if cs[i]['part']=='training' and marks[i][k]is not None];rv=[i for i in marks if cs[i]['part']=='reserve'and marks[i][k]is not None];gt,gr=group(tr,k),group(rv,k);mid=len(tr)//2;i0=tr[mid];q=cs[i0];t=marks[i0][k];a=np.array(q['cameraFrame']);hy=[]
 for id,(P,tags) in ways.items():
  cent=P.mean(0);base=np.array([cent[0],0.,-cent[1]])-C[i0];y=(t[2]-q['principal'][1]-off[i0][1])/q['focalPx'];den=a[1,1]-y*a[2,1]
  if abs(den)<1e-8:continue
  h0=(y*(a[2]@base)-a[1]@base)/den
  if not 35<h0<260:continue
  vv=(np.array([cent[0],h0,-cent[1]])-C[i0])@a.T;u=q['principal'][0]+q['focalPx']*vv[0]/vv[2]+off[i0][0]
  if vv[2]<30 or abs(u-(t[0]+t[1])/2)>23:continue
  if 'building:levels'in tags:
   try:
    levels=float(tags['building:levels'])
    if h0>levels*6.5+15:continue
   except ValueError:pass
  if 'height' in tags:
   try:
    known=float(tags['height'].split()[0])-3.4
    if abs(h0-known)>max(18.,.20*known):continue
   except ValueError:known=None
  else:known=None
  def roof(p):
   h,dx,dy,s=p;xy=(P-cent)*s+cent+[dx,dy];return xy,np.c_[xy[:,0],np.full(len(xy),h),-xy[:,1]]
  def per(p):
   xy,_=roof(p);return signed_dist(np.vstack([xy,(xy+np.roll(xy,-1,axis=0))/2,xy.mean(0)]),P)
  def cost(p):
   xy,V=roof(p);d=per(p);return np.r_[stat(project(V,gt),gt).ravel(),np.maximum(.3-d,0)*5,p[1:3]/6,(p[3]-.85)/.20,(p[0]-(known if known is not None else h0))/(6 if known is not None else 25)]
  # Stage one starts strictly centered; reject degenerate candidates before
  # retrying a second scale. Training only determines the candidate rank.
  sol=[least_squares(cost,[h0,0.,0.,s0],bounds=([25,-10,-10,.35],[260,10,10,1.]),loss='soft_l1',f_scale=1.5,max_nfev=100) for s0 in [.58,.86]]
  feasible=[s for s in sol if per(s.x).min()>-.01]
  if not feasible:continue
  o=min(feasible,key=lambda z:np.linalg.norm(z.fun));xy,V=roof(o.x);e=abs(stat(project(V,gt),gt)).ravel();rr=abs(stat(project(V,gr),gr)).ravel();score=float(np.median(e)+.25*np.mean(e)+.05*np.linalg.norm(o.x[1:3]))
  hy.append(dict(target=k,publicOSMWay=id,tags={k:v for k,v in tags.items()if k in ('name','height','building:levels','building')},mappedBase=P.tolist(),baseWithoutClosingVertex=xy.tolist(),height=float(o.x[0]),params=o.x.tolist(),trainingMedianPx=float(np.median(e)),trainingWorstPx=float(e.max()),reserveMedianPx=float(np.median(rr)),reserveWorstPx=float(rr.max()),perimeterMinimumInsideM=float(per(o.x).min()),score=score,trainingCount=len(tr),reserveCount=len(rv)))
 hy.sort(key=lambda t:t['score']);out.append(dict(target=k,candidateCount=len(hy),candidates=hy[:8]));print('target',k,'possible',len(hy),'top',[(q['publicOSMWay'],round(q['trainingMedianPx'],1),round(q['reserveMedianPx'],1),round(q['reserveWorstPx'],1))for q in hy[:8]],flush=True)
(R/'northern-west-extended-map-fit-private.json').write_text(json.dumps(out,indent=2))
