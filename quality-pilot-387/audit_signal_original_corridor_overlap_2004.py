"""Enumerate old bounded objects that intersect the new source-backed deck.
Read-only audit: do not automatically remove objects by name or bbox."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load(open(R/'original-corridor-deck-context-pilot-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);line=V[:,15,:];results=[]
for o in bpy.context.scene.objects:
 if o.type not in ('MESH','LIGHT','CURVE','EMPTY'):continue
 a=np.array([list(o.matrix_world@Vector(v))for v in o.bound_box]) if o.type in ('MESH','CURVE') else np.array([list(o.matrix_world.translation)])
 c=a.mean(0);sx=np.ptp(a[:,0]);sy=np.ptp(a[:,1]);dist=np.linalg.norm(line[:,:2]-c[:2],axis=1);i=int(dist.argmin());d=float(dist[i]);h=c[2]-line[i,2]
 if d<14 and max(sx,sy)<15 and -3<h<7:
  results.append(dict(name=o.name,type=o.type,center=c.tolist(),extent=(a.max(0)-a.min(0)).tolist(),distanceToDeckCenter=float(d),heightFromDeck=float(h),station=float(np.linspace(D['stationStart'],D['stationEnd'],len(line))[i]),parent=o.parent.name if o.parent else None))
(R/'original-corridor-old-overlap-audit-private.json').write_text(json.dumps(results,indent=2));print('bounded nearby objects',len(results))
