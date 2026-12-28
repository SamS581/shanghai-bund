"""Plan bounded scenic land and seawall closure from actual sky-ID rays and
public OSM mapped promenade/river polygons. No new walkable space.
© OpenStreetMap contributors ODbL 1.0; map ways 160033684 and 71118583."""
from pathlib import Path
import numpy as np,json,xml.etree.ElementTree as ET
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references';d=json.load(open(R/'bright-wedge-sky-plane-audit-private.json'));im=np.array(Image.open(R/'bright-wedge-crop-actual-private.png').convert('RGB'))/255;C=np.array(d['camera']);q=json.load(open(P/'hsbc-customs-contemporary-fit-private.json'));orig=np.array(q['position'])[:2];gps=np.array([121.494336,31.229792]);S=np.array([111320*np.cos(np.deg2rad(31.24)),111132])
r=ET.parse(R/'mid-bund-bank-public-osm-2026-12-28.xml').getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in r.findall('node')}
def poly(id):
 way=next(w for w in r.findall('way')if w.get('id')==id);g=np.array([nd[x.get('ref')]for x in way.findall('nd')]);return (g-gps)*S+orig
water=poly('71118583');land=poly('160033684');inner=poly('160033693')
def inside(p,poly):
 x,y=p;A=poly[:-1];B=poly[1:];m=(A[:,1]>y)!=(B[:,1]>y);q=A[m];r=B[m];return bool(np.count_nonzero(x<(r[:,0]-q[:,0])*(y-q[:,1])/(r[:,1]-q[:,1])+q[:,0])%2)
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
landhits=[];bankhits=[];other=0
for q in d['rays']:
 x,y=q['pixel'];rgb=im[int(y-145),int(x-180)]
 if rgb.min()<=.83:continue
 v=np.array(q['direction']);t0=(-2.8-C[2])/v[2];t1=(-10.44-C[2])/v[2];a=C+t0*v;b=C+t1*v
 if inside(a[:2],land) and not inside(a[:2],water):landhits.append(a);continue
 c=water[:-1];dd=water[1:];w=dd-c;D=c-a[:2];ray=b[:2]-a[:2];den=cross(ray,w);good=abs(den)>1e-8;t=np.zeros(len(c));u=np.zeros(len(c));t[good]=cross(D[good],w[good])/den[good];u[good]=cross(D[good],ray)/den[good];ok=good&(t>=0)&(t<=1)&(u>=0)&(u<=1)
 if ok.any():bankhits.append(a+t[ok].min()*(b-a))
 else:other+=1
A=np.array(landhits);B=np.array(bankhits);assert len(A)>100 and len(B)>100 and other==0
# Explicitly bounded source-end inferred grade, not a measured walkway.
endY=-457.57;endZ=-2.65
def height(y):return endZ+(-3.43-endZ)*np.clip((y-endY)/39.,0,1)
L=[];F=[];cell=1.;lo=A[:,:2].min(0)-7;hi=A[:,:2].max(0)+7
# Pixel-level map evidence guides fit bounds; all four vertices must remain
# within pedestrian outer area and outside the inner hole and public water.
for y in np.arange(np.floor(lo[1]),np.ceil(hi[1]),cell):
 for x in np.arange(np.floor(lo[0]),np.ceil(hi[0]),cell):
  pts=np.array([[x,y],[x+cell,y],[x+cell,y+cell],[x,y+cell]])
  if not all(inside(p,land) and not inside(p,inner) and not inside(p,water)for p in pts):continue
  # Exclude existing near active route region; seam only at actual path end.
  if y<endY-1.0:continue
  o=len(L);L.extend([[float(p[0]),float(p[1]),float(height(p[1]))]for p in pts]);F.append([o,o+1,o+2,o+3])
# Sample precisely the public boundary segment associated with the sky rays,
# choosing the crossing closest to interpolated measured-in-image ray hits.
ys=np.arange(np.floor(B[:,1].min())-5,np.ceil(B[:,1].max())+5,1.);wall=[];wallfaces=[]
for y in ys:
 values=[]
 for a,b in zip(water[:-1],water[1:]):
  if (a[1]-y)*(b[1]-y)>0 or abs(a[1]-b[1])<1e-8:continue
  t=(y-a[1])/(b[1]-a[1])
  if 0<=t<=1:values.append(a[0]+t*(b[0]-a[0]))
 if not values:continue
 nearest=B[np.argmin(abs(B[:,1]-y)),0];x=min(values,key=lambda xx:abs(xx-nearest))
 if abs(x-nearest)>15:continue
 # 3 cm inland avoids z-fighting on precisely shared mapped lower surfaces.
 wall.append([float(x-.03),float(y),-3.43,-10.44])
W=[];WF=[]
for a,b in zip(wall[:-1],wall[1:]):
 if abs(a[1]-b[1])>2 or abs(a[0]-b[0])>12:continue
 o=len(W);W.extend([[a[0],a[1],a[2]],[b[0],b[1],b[2]],[b[0],b[1],b[3]],[a[0],a[1],a[3]]]);WF.append([o,o+1,o+2,o+3])
# Bound closure to actual ray intercepts on its proposed grade, plus a small
# physical edge buffer. This avoids a broad raised shelf on existing context.
# Derive actual world-plane t by fixed-point iteration of the grade formula.
from scipy.spatial import cKDTree
AA=[]
for q in d['rays']:
 x,y=q['pixel'];rgb=im[int(y-145),int(x-180)]
 if rgb.min()<=.83:continue
 v=np.array(q['direction']);t0=(-2.8-C[2])/v[2];a=C+t0*v
 if not (inside(a[:2],land) and not inside(a[:2],water)):continue
 for _ in range(8):
  t0=(height(a[1])-C[2])/v[2];a=C+t0*v
 AA.append(a[:2])
tree=cKDTree(np.array(AA));trimL=[];trimF=[]
for f in F:
 p=np.array(L)[f];c=p.mean(0)[:2]
 if tree.query(c)[0]>2.0:continue
 o=len(trimL);trimL.extend(p.tolist());trimF.append([o,o+1,o+2,o+3])
assert trimF
L,F=trimL,trimF
result=dict(landVertices=L,landFaces=F,wallVertices=W,wallFaces=WF,landRayCount=len(A),bankRayCount=len(B),landBounds=[lo.tolist(),hi.tolist()],limits='OSM outer pedestrian polygon clipped to actual missing sky rays and water test; source-end inferred height blend, mapped river boundary vertical scenic backing, no new walkable route.')
(R/'mapped-gap-trimmed-plan-private.json').write_text(json.dumps(result));print('sky rays',len(A),len(B),'land cells',len(F),'wall faces',len(WF),'bounds',lo,hi)
