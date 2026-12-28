"""Refine source-observed skyline silhouettes and independently associate
public map candidate footprints. Four training and four reserve views;
the known independent Magnolia anchor corrects shared view drift.
Unseen building shape remains inferred."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};A=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in A['independentAnchorOffsets'].items()};M=json.load(open(R/'northern-west-backdrop-roof-marks-private.json'));rough={int(i):v for part in M.values()for i,v in part.items()};marks={}
for i,q in cs.items():
 im=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB')).astype(float);mask=(im[:310,:,0]<205)&((im[:310,:,0]-im[:310,:,2])<36);env=np.full(im.shape[1],310.)
 for x in range(250,680):
  for y in range(105,300):
   if mask[y:y+5,x].sum()>=4:env[x]=y;break
 env=median_filter(env,size=3);ref=[]
 for left,right,top in rough[i]:
  x=np.arange(max(250,left-10),min(679,right+11));y=env[x];mid=(x>left+3)&(x<right-3);base=float(np.median(y[mid]));ok=(y<base+8)&(y>base-10);a=x[ok];b=y[ok]
  if len(a)<8 or abs(base-top)>15:ref.append([left,right,top]);continue
  # Only the contiguous roof segment around the approximate midpoint.
  runs=np.split(a,np.where(np.diff(a)>1)[0]+1);r=min(runs,key=lambda v:abs(np.mean(v)-(left+right)/2))
  if len(r)<8:ref.append([left,right,top]);continue
  ref.append([int(r.min()),int(r.max()),float(np.quantile(env[r],.15))])
 marks[i]=ref
tr=[i for i in marks if cs[i]['part']=='training'];rv=[i for i in marks if cs[i]['part']=='reserve']
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]+off[i]
def ray(i,p):
 q=cs[i];v=np.r_[(p-off[i]-np.array(q['principal']))/q['focalPx'],1.]@np.array(q['cameraFrame']);return v/np.linalg.norm(v)
def tri(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,p in obs:
  v=ray(i,p);m=np.eye(3)-np.outer(v,v);A+=m;b+=m@C[i]
 X=np.linalg.lstsq(A,b,rcond=None)[0];res=least_squares(lambda x:np.concatenate([project(i,x)-p for i,p in obs]),X,loss='soft_l1',f_scale=1.5,max_nfev=100);return res.x
# Geographic metric alignment from actual public matched capture camera metadata.
metadata={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in metadata:
  q=metadata[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
ways={}
for f in ['northern-missing-skyline-public-osm-2026-12-28.xml','mid-bund-bank-public-osm-2026-12-28.xml','west-backdrop-public-osm-2026-12-28.xml']:
 root=ET.parse(R/f).getroot();nd={int(n.get('id')):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')}
 for w in root.findall('way'):
  id=int(w.get('id'));tags={t.get('k'):t.get('v')for t in w.findall('tag')};nodes=[int(n.get('ref'))for n in w.findall('nd')]
  if 'building'not in tags or len(nodes)<4 or not all(n in nd for n in nodes):continue
  p=(np.array([nd[n]for n in nodes])-center)*scale-O
  if np.linalg.norm(p[0]-p[-1])<.01:p=p[:-1]
  if len(p)<3 or np.ptp(p,axis=0).max()>180 or np.ptp(p,axis=0).max()<8:continue
  ways[id]=(p,tags)
out=[]
for k in range(4):
 obs=[(i,np.array([(marks[i][k][0]+marks[i][k][1])*.5,marks[i][k][2]]))for i in tr];x=tri(obs);world=np.array([x[0],-x[2],x[1]]);print('roof center',k,world,flush=True)
 hypotheses=[]
 for id,(P,tags) in ways.items():
  delta=np.linalg.norm(P.mean(0)-world[:2])
  # A nearly collinear route can yield ill-conditioned ray depth;
  # search all map footprints against the actual multi-view silhouette.
  mx,my=P.mean(0)
  i0=tr[1];t=marks[i0][k];q=cs[i0];A0=np.array(q['cameraFrame']);base=np.array([mx,0.,-my])-C[i0]
  y=(t[2]-q['principal'][1]-off[i0][1])/q['focalPx']
  den=A0[1,1]-y*A0[2,1]
  if abs(den)<1e-8:continue
  h0=(y*(A0[2]@base)-A0[1]@base)/den
  if not 35<h0<260:continue
  v=project(i0,np.array([mx,h0,-my]));cx=(t[0]+t[1])/2
  if abs(v[0]-cx)>22:continue
  if 'building:levels'in tags:
   try:
    levels=float(tags['building:levels'])
    if h0>levels*6.5+15:continue
   except ValueError:pass
  def roof(p):
   h,dx,dy,s=p;xy=(P-P.mean(0))*s+P.mean(0)+[dx,dy];return np.c_[xy[:,0],np.full(len(xy),h),-xy[:,1]]
  def pred(i,p):
   v=project(i,roof(p));return np.array([v[:,0].min(),v[:,0].max(),v[:,1].min()])
  def residual(p,rows):return np.concatenate([pred(i,p)-marks[i][k]for i in rows])
  p0=[np.clip(h0,35,230),0,0,.9]
  opt=least_squares(lambda p:np.r_[residual(p,tr),p[1:3]/6,(p[3]-.85)/.20,(p[0]-h0)/25],p0,bounds=([25,-10,-10,.40],[250,10,10,1.]),loss='soft_l1',f_scale=1.5,max_nfev=80)
  e=np.abs(residual(opt.x,tr));rr=np.abs(residual(opt.x,rv));score=float(np.median(e)+.25*np.mean(e)+.05*np.linalg.norm(opt.x[1:3]));hypotheses.append(dict(id=id,tags={k:v for k,v in tags.items()if k in ('name','height','building:levels','building')},base=P.tolist(),roof=roof(opt.x).tolist(),params=opt.x.tolist(),sourceCenterDistanceM=float(delta),trainingMedianPx=float(np.median(e)),trainingWorstPx=float(e.max()),reserveMedianPx=float(np.median(rr)),reserveWorstPx=float(rr.max()),score=score))
 hypotheses.sort(key=lambda t:t['score']);out.append(dict(target=k,triangulatedRoofCenter=world.tolist(),candidates=hypotheses[:4]))
 print('best',[(q['id'],round(q['trainingMedianPx'],1),round(q['reserveMedianPx'],1),round(q['reserveWorstPx'],1),q['tags'])for q in hypotheses[:4]],flush=True)
(R/'northern-west-backdrop-mapsearch-fit-private.json').write_text(json.dumps(dict(marks=marks,targets=out,limits='Roof-center ray triangulation, approximate target silhouettes and public map candidates. Actual baseline/candidate renders required; no shape guarantee.'),indent=2))
