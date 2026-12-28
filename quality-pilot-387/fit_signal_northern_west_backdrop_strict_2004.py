"""Refine visually compatible west-side skyline roofs over actual public
mapped polygons, preserving a perimeter safety margin and no arbitrary
map-offset extrapolation. Candidates require independent render checks.
Source camera anchor corrections exclude the candidate roof target."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'northern-west-backdrop-mapsearch-fit-private.json'));marks={int(i):v for i,v in D['marks'].items()};tr=[i for i in marks if cs[i]['part']=='training'];rv=[i for i in marks if cs[i]['part']=='reserve']
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]+off[i]
def signed_dist(pts,P):
 A=P;B=np.roll(P,-1,axis=0);v=B-A;den=np.maximum(np.sum(v*v,-1),1.e-8);p=pts[:,None,:];t=np.clip(np.sum((p-A)*v,-1)/den,0,1);closest=A+t[...,None]*v;d=np.linalg.norm(closest-p,axis=-1).min(-1)
 y=pts[:,1,None];x=pts[:,0,None];mask=(A[:,1]>y)!=(B[:,1]>y);den0=B[:,1]-A[:,1];den0=np.where(abs(den0)<1.e-12,1.e-12,den0);cross=x<(B[:,0]-A[:,0])*(y-A[:,1])/den0+A[:,0];inside=(np.count_nonzero(mask&cross,axis=-1)%2)==1
 return np.where(inside,d,-d)
out=[]
for k,t in enumerate(D['targets']):
 candidates=[]
 for q in t['candidates']:
  tags=q['tags']
  if tags.get('building') in ('retail','school') or ('name' in tags and q['params'][0]>100):continue
  P=np.array(q['base']);cent=P.mean(0)
  def roof(params):
   h,dx,dy,s=params;xy=(P-cent)*s+cent+[dx,dy];return xy,np.c_[xy[:,0],np.full(len(xy),h),-xy[:,1]]
  def pred(i,p):
   xy,V=roof(p);uv=project(i,V);return np.array([uv[:,0].min(),uv[:,0].max(),uv[:,1].min()])
  def residual(p,rows):return np.concatenate([pred(i,p)-marks[i][k]for i in rows])
  def perimeter(p):
   xy,_=roof(p);return signed_dist(np.vstack([xy,(xy+np.roll(xy,-1,axis=0))/2,xy.mean(0)]),P)
  def cost(p):
   sd=perimeter(p);return np.r_[residual(p,tr),np.maximum(.3-sd,0)*5.,p[1:3]/6,(p[3]-.85)/.20,(p[0]-q['params'][0])/20]
  p0=np.array(q['params']);lo=[25,-12,-12,.35];hi=[250,12,12,1.0];sol=[]
  for s in [p0[3],.65,.85]:
   for shift in [p0[1:3],np.zeros(2)]:
    o=least_squares(cost,np.clip([p0[0],*shift,s],lo,hi),bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=160);sol.append(o)
  feasible=[o for o in sol if perimeter(o.x).min()>-.01]
  if not feasible:continue
  o=min(feasible,key=lambda o:np.linalg.norm(o.fun));xy,V=roof(o.x)
  e=abs(residual(o.x,tr));r=abs(residual(o.x,rv))
  candidates.append(dict(target=k,publicOSMWay=q['id'],tags=tags,mappedBase=P.tolist(),roofXY=xy.tolist(),baseWithoutClosingVertex=xy.tolist(),height=float(o.x[0]),params=o.x.tolist(),trainingMedianPx=float(np.median(e)),trainingWorstPx=float(e.max()),reserveMedianPx=float(np.median(r)),reserveWorstPx=float(r.max()),perimeterMinimumInsideM=float(perimeter(o.x).min()),score=float(np.median(e)+.3*np.mean(e))))
 candidates.sort(key=lambda q:q['score']);out.append(dict(target=k,candidates=candidates))
 print('target',k,[(v['publicOSMWay'],round(v['trainingMedianPx'],1),round(v['reserveMedianPx'],1),round(v['reserveWorstPx'],1),round(v['perimeterMinimumInsideM'],2))for v in candidates],flush=True)
(R/'northern-west-backdrop-strict-fit-private.json').write_text(json.dumps(out,indent=2))
