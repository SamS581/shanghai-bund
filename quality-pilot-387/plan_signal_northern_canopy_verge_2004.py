"""Constrain ambiguous canopy visual hull to actual mapped dry roadside
verges between East Zhongshan No.1 road and Bund promenade. No mapped
individual tree claim; infer spaced scenic trees only where the physical
source silhouette and road boundary agree. Ground/existing scene audit next."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_closing,binary_opening,binary_dilation,label
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()}
meta={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in meta:
  q=meta[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);ctr=G.mean(0);scale=np.array([111320*np.cos(ctr[1]*np.pi/180),111132]);O=np.median((G-ctr)*scale-X,axis=0);root=ET.parse(R/'mid-bund-bank-public-osm-2026-12-28.xml').getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')};roads=[];land=None;buildings=[];water=None
for w in root.findall('way'):
 t={q.get('k'):q.get('v')for q in w.findall('tag')};n=[r.get('ref')for r in w.findall('nd')];p=(np.array([nd[v]for v in n])-ctr)*scale-O
 if 'East Zhongshan No. 1 Road'==t.get('name:en'):roads.append(p)
 if w.get('id')=='160033684':land=p
 if w.get('id')=='71118583':water=p
 if 'building'in t and len(p)>3:buildings.append(p)
def cross(p,Y):
 r=[]
 for a,b in zip(p[:-1],p[1:]):
  if (a[1]-Y)*(b[1]-Y)<=0 and abs(b[1]-a[1])>1.e-6:r.append(a[0]+(Y-a[1])/(b[1]-a[1])*(b[0]-a[0]))
 return r
def inside(p,poly):
 x,y=p;A=poly[:-1];B=poly[1:];m=(A[:,1]>y)!=(B[:,1]>y);q=A[m];r=B[m];return bool(np.count_nonzero(x<(r[:,0]-q[:,0])*(y-q[:,1])/(r[:,1]-q[:,1])+q[:,0])%2)
D=np.load(R/'northern-canopy-visual-hull-private.npz');x,y,z=D['xs'],D['ys'],D['zs'];vol=(D['components']==1);masks={}
for i,q in cs.items():
 a=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB')).astype(float)/255;rr,g,b=a.transpose(2,0,1);m=(g>rr*.82)&(g>b+.018)&(g<.38)&(g>.035);m[:140]=False;m[320:]=False;m[:,400:]=False;m=binary_closing(m,iterations=3);m=binary_opening(m,iterations=2);lab,n=label(m);counts=np.bincount(lab.ravel());counts[0]=0;masks[i]=binary_dilation(lab==np.argmax(counts),iterations=2)
def support(i,X,Y,Z):
 q=cs[i];p=np.array([X,Z,-Y]);v=(p-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*v[:2]/v[2]+off[i]
 if v[2]<30 or v[2]>650 or not(0<uv[0]<1500 and 0<uv[1]<600):return None
 r=max(3,min(65,q['focalPx']*4.2/v[2]));a,b=uv;x0=max(0,int(a-r));x1=min(1500,int(a+r)+1);y0=max(0,int(b-r));y1=min(600,int(b+r)+1);u,w=np.meshgrid(np.arange(x0,x1)-a,np.arange(y0,y1)-b);o=(u*u+w*w<r*r);return float(masks[i][y0:y1,x0:x1][o].mean())
out=[]
for Y in np.arange(-410,-185,8.5):
 road=[q for p in roads for q in cross(p,Y)];la=sorted(cross(land,Y))
 if not road or len(la)<2:continue
 edge=la[-2];low=max(road)+6;hi=edge+1.5
 if hi-low<1:continue
 j=np.argmin(abs(y-Y));cand=[]
 for X in np.arange(low,hi+.1,1.):
  if inside([X,Y],water)or any(inside([X,Y],p)for p in buildings):continue
  k=np.argmin(abs(x-X));zs=z[vol[k,j]]
  if len(zs)<3:continue
  for Z in zs:
   if not 4<=Z<=16:continue
   tr=[v for i,q in cs.items()if q['part']=='training' and (v:=support(i,X,Y,Z))is not None]
   if len(tr)<3 or min(tr)<.45 or np.median(tr)<.65:continue
   rv=[v for i,q in cs.items()if q['part']=='reserve' and (v:=support(i,X,Y,Z))is not None]
   # Training only choice; reserve evidence reported separately.
   score=float(np.median(tr))-.025*abs(X-(low+hi)/2)-.005*abs(Z-9.)
   cand.append((score,X,Z,tr,rv,len(zs)))
 if not cand:continue
 sc,X,Z,tr,rv,h=max(cand,key=lambda q:q[0]);out.append(dict(worldXY=[float(X),float(Y)],canopyCenterHeightM=float(Z+3.4),trainGreenFractions=tr,reserveGreenFractions=rv,medianTrainGreen=float(np.median(tr)),medianReserveGreen=float(np.median(rv))if rv else None,publicOSMWay=160033684,vergeDistanceFromRoadM=float(X-max(road)),hullVerticalVoxels=h))
(R/'northern-canopy-verge-candidates-private.json').write_text(json.dumps(out,indent=2));print('ground-eligible inferred tree row centers',len(out),'reserved median',np.median([q['medianReserveGreen']for q in out if q['medianReserveGreen'] is not None])if out else None)
for a in out:print(np.round(a['worldXY'],1),a['canopyCenterHeightM'],round(a['medianTrainGreen'],2),round(a['medianReserveGreen'],2)if a['medianReserveGreen']is not None else None)
