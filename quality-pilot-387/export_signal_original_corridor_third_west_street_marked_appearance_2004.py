"""Project training-only static road colors onto existing physical scene
ground intersections. This checks where the current approximate geometry
actually falls; it does not triangulate or claim surveyed road shape."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.load(open(R/'original-corridor-third-west-street-marked-appearance-rays-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();out=[];cols=[];views=[];names=[];c=collections.Counter()
for q in D:
 o=Vector(q['origin'])
 for ray,rgb in zip(q['directions'],q['rgb']):
  if ray[2]>-.02:continue
  ok,p,n,ix,ob,M=s.ray_cast(dep,o,Vector(ray),distance=100.)
  if not ok or ob.type!='MESH' or n.z<.64 or (p-o).length<14 or p.x>-12 or not -8<p.z<.8:continue
  name=ob.name
  if any(k in name.lower()for k in ('roof','tree','canopy','wall','vessel','water','shrub','building','visitor','rail')) or not any(k in name.lower()for k in ('road','street','ground','terrain','sidewalk','asphalt','plaza','paving')):continue
  out.append(list(p));cols.append(rgb);views.append(q['row']);names.append(name);c[name]+=1
np.savez_compressed(R/'original-corridor-third-west-street-marked-appearance-hits-private.npz',world=np.asarray(out),color=np.asarray(cols,dtype=np.uint8),view=np.asarray(views),name=np.asarray(names));print('physical ground color-hit count',len(out),'per object',c)
