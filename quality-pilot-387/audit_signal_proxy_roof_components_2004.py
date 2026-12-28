"""Audit the connected physical proxy component for each independently
training-fit roof-height hypothesis. No scene changes."""
import bpy,numpy as np,json
from pathlib import Path
from collections import defaultdict,deque
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.load(open(R/'northern-proxy-roof-height-connected-sky-hypotheses-private.json'));o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;V=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices]);by=defaultdict(list)
for f in m.polygons:
 for i in f.vertices:by[i].append(f.index)
out=[]
for d in D:
 f0=int(d['face']);seen={f0};q=deque([f0]);vs=set()
 while q and len(seen)<1500:
  f=m.polygons[q.popleft()]
  for i in f.vertices:
   vs.add(i)
   for j in by[i]:
    if j not in seen:seen.add(j);q.append(j)
 ids=sorted(vs);X=V[ids];lo=X.min(0);hi=X.max(0);top=[i for i in ids if V[i,2]>hi[2]-.5];mats=sorted(set(m.materials[m.polygons[i].material_index].name for i in seen));o0=dict(**d,componentFaces=sorted(seen),componentVertices=ids,roofVertices=top,currentHeightM=float(hi[2]-lo[2]),xyExtent=(hi-lo)[:2].tolist(),baseZ=float(lo[2]),topZ=float(hi[2]),materials=mats)
 out.append(o0);print('component',f0,'faces',len(seen),'vertices',len(ids),'roof',len(top),'height',float(hi[2]-lo[2]),'xy extent',(hi-lo)[:2], 'materials',mats,flush=True)
(R/'northern-proxy-roof-component-audit-private.json').write_text(json.dumps(out,indent=2))
