"""Exact 2D footprint exclusion and bounded height seam; no Blender needed."""
import json,numpy as np,collections,math
from pathlib import Path
from osgeo import ogr
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
P=Path.cwd()
D=json.load((P/'north-ground-source-candidate-corrected-private.json').open());V=np.array(D['vertices']);F=D['faces'];region=ogr.CreateGeometryFromWkt(D['region_wkt'])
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
  for p in polys(g):m.AddGeometry(p)
 return m.UnionCascaded()
def point(p):
 g=ogr.Geometry(ogr.wkbPoint);g.AddPoint_2D(float(p[0]),float(p[1]));return g
native_faces=[];native_vertices=[];nativeInvalidConservativeHull=0
for o in N['objects']:
 for a in o['faces']:
  a=np.asarray(a,float);g=poly(a)
  # Two native polygons can self-intersect in XY despite valid 3D triangles.
  # Conservatively exclude their whole convex hull rather than ignore any overlap.
  if not g.IsValid():
   g=g.ConvexHull();nativeInvalidConservativeHull+=1
  if g.GetArea()>1e-5:
   native_faces.append(g);native_vertices.extend(a.tolist())
assert native_faces
old=union(native_faces);nV=np.asarray(native_vertices);source_interpolator=LinearNDInterpolator(V[:,:2],V[:,2]);tree=cKDTree(V[:,:2])
# Existing boundary height sampling at original/native polygon vertices.
dedup={}
for v in nV:
 key=tuple(np.round(v[:2],5));dedup.setdefault(key,[]).append(v[2])
NV=np.array([[*p,float(np.median(z))] for p,z in dedup.items()]);ntree=cKDTree(NV[:,:2]);native_interp=LinearNDInterpolator(NV[:,:2],NV[:,2])
bd=old.Boundary()
vertices=[];faces=[];lookup={};counts=collections.Counter();area=0;seam=[]
for f in F:
 g=poly(V[f]);cut=g.Difference(old)
 for p in polys(cut):
  if p.GetArea()<1e-4:continue
  if p.GetGeometryCount()!=1:counts['holesSkipped']+=1;continue
  ring=p.GetGeometryRef(0);coords=np.array([(round(ring.GetX(i),5),round(ring.GetY(i),5)) for i in range(ring.GetPointCount()-1)])
  if len(set(map(tuple,coords)))<3:counts['degenerateSkipped']+=1;continue
  z=np.asarray(source_interpolator(coords),float);d,idx=tree.query(coords)
  z[d<.001]=V[idx[d<.001],2]
  if not np.isfinite(z).all():counts['noHeightSkipped']+=1;continue
  # Exact clipping can introduce new seam vertices. At shared boundary only,
  # use actual old terrain depth where its interpolation is defensible.
  d_edge=np.array([bd.Distance(point(c)) for c in coords]);on=d_edge<.03
  if on.any():
   nz=np.asarray(native_interp(coords[on]),float)
   nd,ni=ntree.query(coords[on]);nz[nd<.001]=NV[ni[nd<.001],2]
   dz=nz-z[on]
   if not np.isfinite(nz).all() or (abs(dz)>3.5).any():counts['unqualifiedSeamSkipped']+=1;continue
   seam.extend(abs(dz).tolist());z[on]=nz
  signed=float(np.sum(coords[:,0]*np.roll(coords[:,1],-1)-np.roll(coords[:,0],-1)*coords[:,1]))*.5
  if signed<0:coords=coords[::-1];z=z[::-1]
  ix=[]
  for c,h in zip(coords,z):
   key=tuple(c)
   if key not in lookup:lookup[key]=len(vertices);vertices.append([float(c[0]),float(c[1]),float(h)])
   ix.append(lookup[key])
  if len(ix)!=len(set(ix)):counts['duplicateVertexSkipped']+=1;continue
  faces.append(ix);area+=p.GetArea()
# Only public source-matched water boundary edges already independently qualified;
# retest after exact subtraction. No artificial crop/hole closure.
E=collections.Counter(tuple(sorted((f[i],f[(i+1)%len(f)]))) for f in faces for i in range(len(f)))
W=[r for f in P.glob('overture-water-*-public-wkb.json') for r in json.load(f.open())['features']]
r=next(r for r in W if any(str(s.get('record_id')).startswith('r16334990@') for s in r['sources']))
O=(121.48613,31.2397);S=(111320*math.cos(math.radians(O[1])),111125)
a=json.loads(ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry'])).ExportToJson())
def cv(v):return [(v[0]-O[0])*S[0],(v[1]-O[1])*S[1]] if isinstance(v[0],(int,float)) else [cv(x) for x in v]
a['coordinates']=cv(a['coordinates']);river=ogr.CreateGeometryFromJson(json.dumps(a));riverbd=river.Boundary()
A=np.asarray(vertices);skirts=[];length=0
for (i,j),n in E.items():
 if n!=1:continue
 p,r=A[i],A[j];mid=(p+r)/2
 if max(riverbd.Distance(point(c)) for c in (p,r,mid))>.10:continue
 if abs(p[1]-1344)<.001 and abs(r[1]-1344)<.001:continue
 if min(p[2],r[2])< -7.3034+.2:continue
 if min(bd.Distance(point(c)) for c in (p,r,mid))<.03:continue
 skirts.append([i,j]);length+=float(np.linalg.norm(p[:2]-r[:2]))
assert max(E.values())<=2 and len(faces)==len(set(tuple(sorted(f)) for f in faces))
# Exact area check using projected geometry union, not sample-based overlap.
new=union([poly(A[f]) for f in faces]);inter=new.Intersection(old).GetArea()
assert inter<.10 and new.Difference(region).GetArea()<.10
report=dict(nativeInvalidConservativeHull=nativeInvalidConservativeHull,sourceOriginalAreaM2=D['report']['mesh_area_m2'],nativeOverlapRemovedM2=float(region.Intersection(old).GetArea()),clippedAreaM2=float(new.GetArea()),projectedFaceAreaSumM2=area,postClipNativeOverlapM2=float(inter),postClipOutsideSourceLandM2=float(new.Difference(region).GetArea()),vertices=len(vertices),faces=len(faces),skipped=dict(counts),seamHeightAdjustments=len(seam),seamMaxAdjustmentM=max(seam) if seam else 0.,exactRiverSkirtEdges=len(skirts),exactRiverSkirtLengthM=length,nonmanifoldEdges=sum(n>2 for n in E.values()),limits='Exact existing render-enabled native terrain footprint exclusion. Source ground proxy retained except shared seam within 3.5m inferred uncertainty; unqualified polygons omitted. Skirt only actual relation boundary, not crop edges. No building, texture, lighting or actual scene change.')
(P/'north-ground-anti-duplicate-candidate-private.json').write_text(json.dumps(dict(report=report,vertices=vertices,faces=faces,shoreEdges=skirts,existingTerrainMaterial=N['objects'][next(i for i,o in enumerate(N['objects']) if o['name']=='2004 public-map north scenic terrain')]['materials']),separators=(',',':')));print(json.dumps(report,indent=2))
