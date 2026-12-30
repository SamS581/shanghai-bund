"""Only native-context candidate shoreline boundary edges, no fictitious cliffs at crop edges."""
from pathlib import Path
import json,collections,math
import numpy as np
from osgeo import ogr
P=Path(__file__).resolve().parent
O=(121.48613,31.2397);S=(111320*math.cos(math.radians(O[1])),111125)
def proj(g):
 d=json.loads(g.ExportToJson())
 def cv(a):return [(a[0]-O[0])*S[0],(a[1]-O[1])*S[1]] if isinstance(a[0],(float,int)) else [cv(v) for v in a]
 d['coordinates']=cv(d['coordinates']);return ogr.CreateGeometryFromJson(json.dumps(d))
def point(x,y):
 p=ogr.Geometry(ogr.wkbPoint);p.AddPoint_2D(float(x),float(y));return p
D=json.load((P/'north-ground-source-candidate-private.json').open());V=np.array(D['vertices']);F=D['faces']
W=[r for f in P.glob('overture-water-*-public-wkb.json') for r in json.load(f.open())['features']]
r=next(r for r in W if any(str(s.get('record_id')).startswith('r16334990@') for s in r['sources']))
river=proj(ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry'])));bd=river.Boundary()
E=collections.Counter(tuple(sorted((f[i],f[(i+1)%len(f)]))) for f in F for i in range(len(f)))
assert max(E.values())<=2
edge=[]; total=0;skipped=0;other=0
for (a,b),n in E.items():
 if n!=1:continue
 p,q=V[a],V[b];mid=(p+q)*.5
 err=max(bd.Distance(point(*p[:2])),bd.Distance(point(*q[:2])),bd.Distance(point(*mid[:2])))
 if err>.1:other+=1;continue
 # Explicitly omit crop closure segments at pre-existing native river extent.
 if abs(p[1]-1344)<.001 and abs(q[1]-1344)<.001:skipped+=1;continue
 if min(p[2],q[2])< -7.3034+.2:skipped+=1;continue
 edge.append([a,b]);total+=float(np.linalg.norm(p[:2]-q[:2]))
rec=dict(upper_geometry_vertices=len(V),upper_geometry_faces=len(F),nonmanifold_edges=sum(n>2 for n in E.values()),candidate_river_boundary_count=len(edge),candidate_river_boundary_length_m=total,excluded_other_open_edges=other,excluded_close_or_submerged_edges=skipped,limits="Exact Overture northern river relation boundary only. Physical retaining material/top datum inferred, no surveyed wall profile; vertical skirt only on matched real water boundary. Crop boundary and unsupported holes remain unclosed and require native visibility gate.")
(P/'north-ground-shoreline-edge-candidate-private.json').write_text(json.dumps(dict(report=rec,edges=edge),separators=(',',':')));print(json.dumps(rec,indent=2))
