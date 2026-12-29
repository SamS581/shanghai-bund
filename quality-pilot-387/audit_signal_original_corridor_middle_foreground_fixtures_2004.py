"""Audit fixture geometry in the existing private physical scene without changing it.
Find visible legacy lamp or bollard objects and the exact regional rail materials;
record local dimensions and region clearance for later source-only validation.
"""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';assert 'integrated-static-cache' in bpy.data.filepath
D=[json.loads((R/f'original-corridor-{r}-refined-deck-private.json').read_text())for r in ('third','fourth')];V=np.concatenate([np.asarray(q['vertices']).reshape(-1,31,3)for q in D]);rail=np.concatenate([np.array(q['rail'])for q in D]);out=[]
for o in bpy.context.scene.objects:
 name=o.name.lower()
 if not any(k in name for k in ('lamp','lantern','bollard','shade','rail','mast','fixture','pier')):continue
 if o.hide_render:continue
 if o.type=='LIGHT':
  a=np.array(o.matrix_world.translation);near=int(np.argmin(np.linalg.norm(rail[:,:2]-a[:2],axis=1)));dist=float(np.linalg.norm(rail[near,:2]-a[:2]));extent=None;center=a.tolist();rel=float(a[2]-rail[near,2]);materials=[]
 elif o.type=='MESH':
  v=np.array([o.matrix_world@__import__('mathutils').Vector(x)for x in o.bound_box]);lo=v.min(0);hi=v.max(0);a=(lo+hi)/2;near=int(np.argmin(np.linalg.norm(rail[:,:2]-a[:2],axis=1)));dist=float(np.linalg.norm(rail[near,:2]-a[:2]));extent=(hi-lo).tolist();center=a.tolist();rel=float(a[2]-rail[near,2]);materials=[m.name if m else None for m in o.data.materials]
 else:continue
 out.append(dict(name=o.name,type=o.type,vertices=len(o.data.vertices) if o.type=='MESH' else 0,materials=materials,center=center,extent=extent,railDistanceM=dist,centerHeightAboveGroundM=rel))
(R/'original-corridor-middle-foreground-fixture-inventory-private.json').write_text(json.dumps(out,indent=2));print('fixture objects',len(out),'near rail',sum(q['railDistanceM']<25 for q in out),flush=True)
