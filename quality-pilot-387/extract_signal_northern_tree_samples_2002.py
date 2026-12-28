"""Read-only actual crown/branch point samples and trunk bases for source-only
scale diagnosis. No changes to tree geometry."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';rng=np.random.default_rng(2002);out={};rep={}
for j in (1,2,3,4,5):
 nm=f'1947 inferred northern tree {j:02d}';leaf=bpy.data.objects.get(nm+' leaves');branch=bpy.data.objects.get(nm+' branches')
 if not leaf or not branch:continue
 B=np.array([list(branch.matrix_world@v.co)for v in branch.data.vertices]);root=B[B[:,2]<B[:,2].min()+.3].mean(0)
 V=np.array([list(leaf.matrix_world@leaf.data.vertices[k].co)for k in rng.choice(len(leaf.data.vertices),min(12000,len(leaf.data.vertices)),replace=False)])
 P=V[:,[0,2,1]];P[:,2]*=-1;rootP=root[[0,2,1]];rootP[2]*=-1
 out[f'tree{j:02d}']=P;out[f'root{j:02d}']=rootP
 rep[str(j)]={'samples':len(P),'heightM':float(V[:,2].max()-root[2]),'horizontalWidthM':np.ptp(V[:,:2],axis=0).tolist(),'materialCount':len(leaf.data.materials)}
(R/'northern-tree-samples-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(R/'northern-tree-samples-private.npz',**out);print(rep,flush=True)
