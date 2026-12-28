"""Test whether two observed upper towers belong to adjacent mapped podium
footprints rather than forced containment in one footprint. Independent
anchor correction, actual map polygons, reserve source marks only for
evaluation. Do not select solely on scores."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial import Delaunay
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};P0=np.array(Q['sharedMappedFootprint']);center0=P0.mean(0);M=json.load(open(R/'northern-skyline-twin-roof-marks-private.json'));tr={int(i):v for i,v in M['train'].items()};rv={int(i):v for i,v in M['reserve'].items()}
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
root=ET.parse(R/'northern-missing-skyline-public-osm-2026-12-28.xml').getroot();nd={int(n.get('id')):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')};ways={}
for w in root.findall('way'):
 id=int(w.get('id'));tags={t.get('k'):t.get('v')for t in w.findall('tag')};nodes=[int(n.get('ref'))for n in w.findall('nd')]
 if 'building'not in tags or len(nodes)<4 or not all(n in nd for n in nodes):continue
 p=(np.array([nd[n]for n in nodes])-center)*scale-O
 if np.linalg.norm(p[0]-p[-1])<.01:p=p[:-1]
 if len(p)<3 or np.linalg.norm(p.mean(0)-center0)>115 or np.ptp(p,axis=0).max()>150 or np.ptp(p,axis=0).max()<10:continue
 ways[id]=(p,tags)
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]+off[i]
out=[]
for k in range(2):
 candidates=[]
 for id,(P,tags) in ways.items():
  cent=P.mean(0);_,_,axis=np.linalg.svd(P-cent,full_matrices=False);coords=(P-cent)@axis.T;half=np.ptp(coords,axis=0)*.5
  lo=[-1,-1,80,10,10];hi=[1,1,145,min(50,2*half[0]-1.4),min(50,2*half[1]-1.4)]
  if hi[3]<=11 or hi[4]<=11:continue
  def polygon(p):
   fx,fy,h,w,d=p;x=fx*(half[0]-w/2-.65);y=fy*(half[1]-d/2-.65);xy=np.array([[x-w/2,y-d/2],[x+w/2,y-d/2],[x+w/2,y+d/2],[x-w/2,y+d/2]])@axis+cent;return xy,np.c_[xy[:,0],np.full(4,h),-xy[:,1]]
  hull=Delaunay(P)
  def pred(i,p):
   xy,V=polygon(p);v=project(i,V);return np.array([v[:,0].min(),v[:,0].max(),v[:,1].min()])
  def residual(p,rows):return np.concatenate([pred(i,p)-v[k]for i,v in rows.items()])
  def cost(p):
   xy,_=polygon(p);contain=hull.find_simplex(xy)>=0;return np.r_[residual(p,tr),np.zeros(4)+np.where(contain,0.,10.),(p[3]-27)/15,(p[4]-26)/15]
  sols=[]
  for x in [-.35,.35]:
   for y in [-.35,.35]:
    o=least_squares(cost,[x,y,113,min(25,hi[3]-.1),min(25,hi[4]-.1)],bounds=(lo,hi),loss='soft_l1',f_scale=1.,max_nfev=90);sols.append(o)
  o=min(sols,key=lambda v:np.linalg.norm(v.fun));xy,V=polygon(o.x);inside=hull.find_simplex(xy)>=0
  if not inside.all():continue
  t=abs(residual(o.x,tr));r=abs(residual(o.x,rv))
  candidates.append(dict(id=id,tags={k:v for k,v in tags.items()if k in ('building','name','height','building:levels')},mappedBase=P.tolist(),base=xy.tolist(),roof=V.tolist(),trainingMedianPx=float(np.median(t)),trainingWorstPx=float(t.max()),reserveMedianPx=float(np.median(r)),reserveWorstPx=float(r.max()),params=o.x.tolist(),score=float(np.median(t)+.3*np.mean(t))))
 candidates.sort(key=lambda q:q['score']);out.append(dict(tower=k,candidates=candidates[:5]));print('tower',k,[(v['id'],round(v['trainingMedianPx'],1),round(v['reserveMedianPx'],1),round(v['reserveWorstPx'],1),v['tags'])for v in candidates[:5]],flush=True)
(R/'northern-skyline-twin-adjacent-variants-private.json').write_text(json.dumps(out,indent=2))
