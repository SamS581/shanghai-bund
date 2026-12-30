"""Fix analytic validation interpolation defect: explicitly triangulate source patch
faces without moving any original vertex, use exact face-constrained barycentric height
instead of global scattered Delaunay across the excluded native boundary."""
import json,numpy as np,collections
from pathlib import Path
from osgeo import ogr
P=Path.cwd();D=json.load((P/'named-raffles-local-foundation-private.json').open());V=np.array(D['vertices']);F=D['faces']
def area(v):return .5*np.sum(v[:,0]*np.roll(v[:,1],-1)-np.roll(v[:,0],-1)*v[:,1])
def bary(p,t):
 a,b,c=t;M=np.c_[b-a,c-a];det=np.linalg.det(M)
 if abs(det)<1e-9:return None
 u,v=np.linalg.solve(M,p-a);return np.array([1-u-v,u,v])
def polygon(f):
 r=ogr.Geometry(ogr.wkbLinearRing)
 for p in V[f]:r.AddPoint_2D(*p[:2])
 r.CloseRings();g=ogr.Geometry(ogr.wkbPolygon);g.AddGeometry(r);return g
def triangulate(face):
 # Ear clipping with inside-or-on rejection, then relaxed strict inside only for
 # collinear boundary points. Preserve all original vertices and area.
 f=face.copy();out=[]
 while len(f)>3:
  found=False
  for strict in (False,True):
   for j in range(len(f)):
    tri=[f[j-1],f[j],f[(j+1)%len(f)]];t=V[tri,:2]
    if area(t)<1e-8:continue
    blocked=False
    for k in f:
     if k in tri:continue
     b=bary(V[k,:2],t)
     if b is not None and np.min(b)>(1e-8 if strict else -1e-8):blocked=True;break
    if blocked:continue
    out.append(tri);del f[j];found=True;break
   if found:break
  if not found:raise ValueError(('no ear',face,f))
 assert area(V[f,:2])>1e-8
 out.append(f)
 a=polygon(face).GetArea();b=sum(polygon(t).GetArea() for t in out);assert abs(a-b)<1e-4
 return out
tris=[];byface=[]
for f in F:
 ts=triangulate(f);tris.extend(ts);byface.append(ts)
E=collections.Counter(tuple(sorted((f[i],f[(i+1)%3])))for f in tris for i in range(3));assert max(E.values())<=2
old=D['groundSamples'];new=[];values=[]
for x,y,z in old:
 p=np.array([x,y]);heights=[]
 for t in tris:
  b=bary(p,V[t,:2])
  if b is not None and b.min()>=-1e-7:
   heights.append(float(b@V[t,2]))
 if heights:
  assert max(heights)-min(heights)<1e-3
  zz=float(np.median(heights));values.append(zz-z)
 else:zz=z
 new.append([x,y,zz])
# No source geometry moves and XY sample probes remain identical.
report={**D['report'],'triangulatedFaces':len(tris),'unchangedSourceVertices':len(V),'correctedAnalyticLocalProbes':len(values),'maxPriorUnconstrainedInterpolationDisagreementM':float(max(map(abs,values))),'medianPriorUnconstrainedInterpolationDisagreementM':float(np.median(np.abs(values))),'oldSourceProxyProbe97':old[97][2],'exactSourceTriangleProbe97':new[97][2],'limitsCorrection':'The original 3D clipped patch has nonplanar polygons at inherited terrain seams. Global scattered Delaunay can cross an excluded polygon and is not the intended surface. Explicitly triangulate unchanged source vertices with exact projected area and compute independent face-constrained barycentric expected elevations. No threshold change.'}
out={**D,'faces':tris,'groundSamples':new,'report':report}
(P/'named-raffles-local-foundation-triangulated-private.json').write_text(json.dumps(out,separators=(',',':')))
print(json.dumps(report,indent=2))
