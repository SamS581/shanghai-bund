"""Plan anonymous background visitors only on the real mapped dry northern
promenade beyond the active route end. Source photos constrain broad visible
crowd density, not individual identities/poses. Existing real scan library
and actual ground/obstacle audit are required before rendering.
© OpenStreetMap contributors ODbL 1.0."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()}
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);ctr=G.mean(0);scale=np.array([111320*np.cos(ctr[1]*np.pi/180),111132]);O=np.median((G-ctr)*scale-X,axis=0);root=ET.parse(R/'mid-bund-bank-public-osm-2026-12-28.xml').getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')};polys={}
for w in root.findall('way'):
 id=w.get('id')
 if id not in ['160033684','160033693','71118583']:continue
 n=[r.get('ref')for r in w.findall('nd')];polys[id]=(np.array([nd[v]for v in n])-ctr)*scale-O
def inside(p,poly):
 x,y=p;A=poly[:-1];B=poly[1:];m=(A[:,1]>y)!=(B[:,1]>y);q=A[m];r=B[m];return bool(np.count_nonzero(x<(r[:,0]-q[:,0])*(y-q[:,1])/(r[:,1]-q[:,1])+q[:,0])%2)
# Not person-specific segmentation: dark/varied clothing region fraction in
# projected broad head/foot rectangle. Candidate grid independent of image.
images={i:np.asarray(Image.open(R/f'northern-missing-skyline-{q["part"]}{i}-private.jpg').convert('RGB')).astype(float)/255 for i,q in cs.items()}
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:2]/v[2]+off[i],v[2]
def evidence(i,x,y):
 z=-3.43;head,d=project(i,np.array([x,z+1.62,-y]));foot,_=project(i,np.array([x,z+.05,-y]))
 if not 18<d<260 or not (5<head[0]<650 and 230<head[1]<550 and 5<foot[0]<650 and foot[1]<590):return None
 r=max(2,min(15,int(cs[i]['focalPx']*.5/d)));u=int((head[0]+foot[0])/2);v0=max(0,int(head[1]));v1=min(600,int(foot[1]+1));a=images[i][v0:v1,max(0,u-r):min(1500,u+r+1)]
 if not a.size:return None
 g=a.mean(-1);dark=((g<.40)&(g>.025));return float(dark.mean()),float(d)
rng=np.random.default_rng(20261228);cands=[]
for y0 in np.arange(-451.,-220.,2.8):
 for x0 in np.arange(0.,177.,2.8):
  x=x0+rng.uniform(-.45,.45);y=y0+rng.uniform(-.45,.45)
  # At least 1.5m from outer dry boundary and water, never occupy mapped inner hole.
  pts=[[x+dx,y+dy]for dx,dy in [(0,0),(1.5,0),(-1.5,0),(0,1.5),(0,-1.5)]]
  if not all(inside(p,polys['160033684']) and not inside(p,polys['160033693']) and not inside(p,polys['71118583'])for p in pts):continue
  tr=[v for i,q in cs.items()if q['part']=='training' and (v:=evidence(i,x,y))is not None]
  if len(tr)<2 or np.median([v[0]for v in tr])<.24:continue
  rv=[v for i,q in cs.items()if q['part']=='reserve' and (v:=evidence(i,x,y))is not None]
  cands.append(dict(positionXY=[float(x),float(y)],medianTrainDark=float(np.median([v[0]for v in tr])),medianReserveDark=float(np.median([v[0]for v in rv]))if rv else None,medianDepthM=float(np.median([v[1]for v in tr])),random=float(rng.random())))
(R/'northern-scenic-crowd-map-plan-private.json').write_text(json.dumps(cands,indent=2));print('map/photo candidate positions',len(cands),'depth range', (min(q['medianDepthM']for q in cands),max(q['medianDepthM']for q in cands))if cands else None)
