"""Re-open selected observed-hull crown and verify physical leaf/branch
objects, source permit volume, and actual scene geometry counts."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;H=np.load(O/'roadside-crown-hull-private.npz');rep=json.load(open(O/'roadside-crown-render-public.json'))
leaf=s.objects['1983 new source bounded curved leaf volume'];br=s.objects['1983 new hull connected branch network']
assert not leaf.hide_render and not br.hide_render and len(leaf.data.polygons)==rep['leafTriangles'] and len(br.data.polygons)==rep['branchQuads']
a=np.array([leaf.matrix_world@v.co for v in leaf.data.vertices],np.float32);p=a[:,[0,2,1]]*np.array([1,1,-1]);bounds=np.array([H['points'].min(0)-.3,H['points'].max(0)+.3]);inside=np.all((p>=bounds[0])&(p<=bounds[1]),axis=1);assert inside.mean()>.999
res={'leafTriangles':len(leaf.data.polygons),'branchQuads':len(br.data.polygons),'physicalLeafVertices':len(a),'withinExpandedHullBoundsFraction':float(inside.mean()),'leafGeometrySHA256':hashlib.sha256(a.astype('<f4').tobytes()).hexdigest()}
(O/'roadside-crown-reopen-public.json').write_text(json.dumps(res,indent=2));print('CROWN REOPEN VERIFIED',res,flush=True)
