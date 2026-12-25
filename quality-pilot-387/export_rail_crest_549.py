"""Export physical rail cap grid, current geometry only."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';o=bpy.data.objects['solid continuous rail cap'];v=np.array([list(o.matrix_world@x.co) for x in o.data.vertices]);z=-v[:,1];zs=np.arange(z.min()+.1,z.max()-.1,.20);r=[]
for zz in zs:
 a=v[abs(z-zz)<.17]
 if len(a)<2:continue
 t=a[a[:,2]>a[:,2].max()-.015];r.append([float(zz),float(t[:,0].mean()),float(t[:,2].mean())])
(p/'rail-crest-current-549-private.json').write_text(json.dumps(r));print('rail crest samples',len(r),'span',r[0][0],r[-1][0])
