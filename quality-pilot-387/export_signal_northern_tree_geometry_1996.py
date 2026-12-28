"""Export private source-coordinate samples of selected inferred northern
tree leaves/branches and actual bounds for training-only silhouette audit."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;out={};pub=[]
for o in s.objects:
 if o.type!='MESH' or not o.name.startswith('1947 inferred northern tree '):continue
 q=np.array([o.matrix_world@v.co for v in o.data.vertices],np.float32);p=q[:,[0,2,1]].copy();p[:,2]*=-1
 name=o.name;key=name.replace(' ','_');out[key]=p
 pub.append({'name':name,'vertices':len(p),'dimensionsM':np.ptp(p,axis=0).tolist()})
 print(name,len(p),np.ptp(p,axis=0),flush=True)
np.savez_compressed(R/'northern-inferred-tree-geometry-private.npz',**out)
(R/'northern-inferred-tree-bounds-public.json').write_text(json.dumps({'limits':'Actual existing inferred model meshes, not surveyed trees.','objects':pub},indent=2))
