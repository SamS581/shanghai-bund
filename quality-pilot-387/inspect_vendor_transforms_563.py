import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';r=[]
for o in bpy.data.objects:
 if o.name.startswith('561 ') and o.type=='MESH':
  v=np.array([list(o.matrix_world@v.co) for v in o.data.vertices]);r.append({'name':o.name,'parent':o.parent.name if o.parent else None,'center':v.mean(0).tolist(),'min':v.min(0).tolist(),'max':v.max(0).tolist()})
(p/'vendor-563-centers-private.json').write_text(json.dumps(r,indent=2))
