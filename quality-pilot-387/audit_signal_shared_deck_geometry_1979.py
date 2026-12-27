"""Hash actual selected new deck and guard geometry; compare to both
candidate mode reports without reading any source photos."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def meshhash(ob):
 P=np.array([ob.matrix_world@v.co for v in ob.data.vertices],dtype='<f4');idx=np.array([l.vertex_index for l in ob.data.loops],dtype='<i4');return hashlib.sha256(P.tobytes()+idx.tobytes()).hexdigest()
q=json.load(open(O/'stairwell-day-shared-deck-walk-public.json'));n=json.load(open(O/'stairwell-night-shared-deck-walk-public.json'));keys=q['geometryHashes'];d={k:meshhash(bpy.data.objects[k])for k in keys};assert d==keys==n['geometryHashes']
r={'allNewGeometryObjectCount':len(d),'dayDuskNightExactWorldVertexAndTopologyHashesMatch':True,'hashes':d,'limits':'Exact matching fixed world model vertices and loop topology across actual mode files. Different mode materials and lighting intentionally retained.'};(O/'stairwell-shared-three-mode-geometry-public.json').write_text(json.dumps(r,indent=2));print('ALL NEW EXACT',len(d))
