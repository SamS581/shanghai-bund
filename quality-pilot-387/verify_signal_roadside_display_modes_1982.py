"""Reopen selected scenes and independently verify exact surface geometry
and packed material imagery. Does not infer measured day/night appearance."""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1]
q=json.load(open(O/f'stairwell-display-shared-{mode}-public.json'));s=bpy.context.scene
def h(o):
 p=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4')
 f=np.array([j for q in o.data.polygons for j in (*q.vertices,-1)],dtype='<i4')
 return hashlib.sha256(p.tobytes()+f.tobytes()).hexdigest()
assert {n:h(s.objects[n])for n in q['geometryHashes']}==q['geometryHashes']
images=[i for i in bpy.data.images if any(k in i.name for k in ['1982 shared inferred relative wall albedo','stairwell-actual-logo-native','stairwell-actual-display-native','stairwell-service-fascia-source65'])]
assert len(images)==4 and all(i.packed_file for i in images)
assert all(not s.objects[n].hide_render for n in q['geometryHashes'])
print('REOPEN VERIFIED',mode,len(q['geometryHashes']),len(images),flush=True)
(O/f'stairwell-display-shared-{mode}-reopen-public.json').write_text(json.dumps({'mode':mode,'matchingGeometryHashes':len(q['geometryHashes']),'packedMaterialImages':len(images),'visibleMeshes':len(q['geometryHashes'])},indent=2))
