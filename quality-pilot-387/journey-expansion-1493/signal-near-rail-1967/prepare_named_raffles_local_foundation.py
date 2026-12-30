"""Joined exact named tower-pair source land foundation; no inferred podium.
No broad north scene selection, no fabricated ground beyond actual source."""
import json,numpy as np,collections
from pathlib import Path
from osgeo import ogr
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
P=Path.cwd()
B=json.load((P/'named-raffles-source-facades-private.json').open());rings=[np.array(x) for x in B['polys'].values()]
D=json.load((P/'north-ground-anti-duplicate-candidate-private.json').open());V=np.array(D['vertices']);F=D['faces']
N=json.load((P/'north-native-existing-terrain-footprints-private.json').open())
def poly(points):
 r=ogr.Geometry(ogr.wkbLinearRing)
 for p in points:r.AddPoint_2D(float(p[0]),float(p[1]))
 r.CloseRings();g=ogr.Geometry(ogr.wkbPolygon);g.AddGeometry(r);return g
def polys(g):
 if not g or g.IsEmpty():return
 if g.GetGeometryName()=='POLYGON':yield g
 elif g.GetGeometryName() in ('MULTIPOLYGON','GEOMETRYCOLLECTION'):
  for c in g:yield from polys(c)
def union(gs):
 m=ogr.Geometry(ogr.wkbMultiPolygon)
 for g in gs:
  if not g.IsValid():g=g.ConvexHull()
  for p in polys(g):
   if p.GetArea()>1e-7:m.AddGeometry(p)
 return m.UnionCascaded()
def point(p):
 q=ogr.Geometry(ogr.wkbPoint);q.AddPoint_2D(float(p[0]),float(p[1]));return q
fp=[poly(x) for x in rings];foot=fp[0].Union(fp[1]);assert foot.IsValid()
# A bounded source-ground connector between the exact named footprints, no new mall geometry.
patch=foot.ConvexHull().Buffer(15)
old=union([poly(a)for o in N['objects'] for a in o['faces']]);assert foot.Intersection(old).GetArea()>1
interp=LinearNDInterpolator(V[:,:2],V[:,2]);tree=cKDTree(V[:,:2])
verts=[];faces=[];lookup={}
for f in F:
 g=poly(V[f])
 if not g.Intersects(patch):continue
 for p in polys(g.Intersection(patch)):
  if p.GetArea()<1e-5:continue
  assert p.GetGeometryCount()==1
  r=p.GetGeometryRef(0);coords=np.array([(round(r.GetX(i),5),round(r.GetY(i),5)) for i in range(r.GetPointCount()-1)])
  if len(set(map(tuple,coords)))<3:continue
  z=np.asarray(interp(coords),float);ds,idx=tree.query(coords);z[ds<.001]=V[idx[ds<.001],2]
  assert np.isfinite(z).all()
  signed=np.sum(coords[:,0]*np.roll(coords[:,1],-1)-np.roll(coords[:,0],-1)*coords[:,1])
  if signed<0:coords=coords[::-1];z=z[::-1]
  ix=[]
  for c,h in zip(coords,z):
   key=tuple(c)
   if key not in lookup:lookup[key]=len(verts);verts.append([*map(float,c),float(h)])
   ix.append(lookup[key])
  if len(set(ix))==len(ix):faces.append(ix)
A=np.array(verts);new=union([poly(A[f])for f in faces]);combined=old.Union(new)
area=foot.GetArea();covered=foot.Intersection(combined).GetArea()/area
assert covered>.999 and new.Intersection(old).GetArea()<.01
# Local new patch must physically meet inherited terrain rather than floating island.
assert new.Distance(old)<.01
sample=[p for ring in rings for p in list(ring)+list((ring+np.roll(ring,-1,axis=0))/2)]
x0,x1,y0,y1=foot.GetEnvelope()
for x in np.arange(x0,x1,5):
 for y in np.arange(y0,y1,5):
  if foot.Contains(point((x,y))):sample.append([x,y])
assert len(sample)>40 and all(combined.Buffer(.002).Contains(point(p)) for p in sample)
# New local surface or exact inherited base interpolation near footprint.
native=np.array([v for o in N['objects'] for a in o['faces'] for v in a],float)
nv={}
for v in native:nv.setdefault(tuple(np.round(v[:2],5)),[]).append(v[2])
NV=np.array([[*k,float(np.median(v))] for k,v in nv.items()]);ninterp=LinearNDInterpolator(NV[:,:2],NV[:,2]);ntree=cKDTree(NV[:,:2]);new_interp=LinearNDInterpolator(A[:,:2],A[:,2])
ground=[]
for x,y in sample:
 p=point((x,y));inold=old.Buffer(.001).Contains(p)
 z=float(ninterp([x,y])[0]) if inold else float(new_interp([x,y])[0])
 assert np.isfinite(z)
 ground.append(z)
E=collections.Counter(tuple(sorted((f[k],f[(k+1)%len(f)]))) for f in faces for k in range(len(f)))
assert max(E.values())<=2
report=dict(footprintAreaM2=area,exactTerrainUnionCoverage=covered,existingInheritedGroundM2=float(foot.Intersection(old).GetArea()),localNewGroundM2=float(new.GetArea()),localNewGroundUnderFootprintM2=float(foot.Intersection(new).GetArea()),nativeOverlapM2=float(new.Intersection(old).GetArea()),nativeConnectionDistanceM=float(new.Distance(old)),vertices=len(verts),faces=len(faces),groundSampleCount=len(sample),groundProxyZRangeM=[min(ground),max(ground)],individualCoverage=[float(x.Intersection(combined).GetArea()/x.GetArea()) for x in fp],nonmanifoldEdges=sum(n>2 for n in E.values()),limits='Bounded 15m buffered two-footprint hull, clipping only measured source land candidate and subtracting existing native terrain; no invented mall or grade. Official roof heights unchanged. Actual native vertical and occlusion gates mandatory. No full north ground proposal added.')
(P/'named-raffles-local-foundation-private.json').write_text(json.dumps(dict(report=report,vertices=verts,faces=faces,footprints=[r.tolist() for r in rings],groundSamples=[[*map(float,p),z]for p,z in zip(sample,ground)]),separators=(',',':')));print(json.dumps(report,indent=2))
