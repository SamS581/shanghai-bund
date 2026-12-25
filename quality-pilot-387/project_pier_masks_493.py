"""Project the actual visible Blender pier body meshes to the four reserved
camera positions; compare in the separate fixed-mask evaluation. Geometry
projections are not images or photometric renders."""
import bpy,json,numpy as np,sys
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';cases={q['label']:q for q in json.load(open(p/'rail-holdout-493/cases-private.json'))}
labels=['92.93-holdout','142.73-holdout','163.88-holdout','247.60-holdout'];variant=sys.argv[sys.argv.index('--')+1];out={}
for key in labels:
 q=cases[key];R=np.array(q['RworldToCamera']);C=np.array(q['C']);f=q['focalPx'];size=q['size'];refs=[]
 for o in bpy.data.objects:
  if o.type!='MESH' or o.hide_render or not (o.name.startswith(('inferred granite pier','measured granite pier')) or o.name.startswith('493 measured pier') or o.name.startswith('493 lamp anchored inferred pier')):continue
  v=np.array([o.matrix_world@a.co for a in o.data.vertices]);P=v[:,[0,2,1]].copy();P[:,2]*=-1
  if np.linalg.norm(P.mean(0)-C)>19:continue
  r=(P-C)@R.T
  if np.any(r[:,2]<=.1):continue
  uv=r[:,:2]/r[:,2:]*f+size/2-.5
  if uv.max(0)[0]<0 or uv.min(0)[0]>=size or uv.max(0)[1]<0 or uv.min(0)[1]>=size:continue
  refs.append({'object':o.name,'pixelPolygonVertices':uv.tolist()})
 out[key]=refs
(p/'lamp-pier-493-actual'/f'projected-{variant}.json').write_text(json.dumps(out,indent=2))
