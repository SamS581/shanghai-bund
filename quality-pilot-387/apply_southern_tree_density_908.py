"""Repair the sparse 880 canopy using measured 877 leaf-occupied voxels.
Preserve the 880 physically modeled trunks and measured crown envelopes.
The additional leaves are inferred, constrained to corroborated voxels."""
import bpy,numpy as np,json
from pathlib import Path
p=Path('quality-pilot-387');d=p/'south-plaza-tree-audit-876';r=json.load(open(d/'ornamental-centers-879-public.json'));D=np.load(d/'supported-tree-voxels-877-private.npz');X=D['positions'];S=D['support'];C=np.array([q['centerXZ'] for q in r['rows']]);dist=np.linalg.norm(X[:,None,[0,2]]-C[None,:,:],axis=-1);idx=dist.argmin(1);rad=np.array([q['modeledCrownRadiusM'] for q in r['rows']]);top=np.array([q['groundEstimateY']+q['modeledHeightM'] for q in r['rows']]);mask=(dist[np.arange(len(X)),idx]<rad[idx]+.26)&(X[:,1]>-.55)&(X[:,1]<top[idx]+.25)&(S>=3)
rng=np.random.default_rng(908);V=[];F=[];MI=[]
mats=[bpy.data.materials[f'880 late autumn leaf {i}'] for i in range(6)]
for x,s,j in zip(X[mask],S[mask],idx[mask]):
 B=x[[0,2,1]].copy();B[1]*=-1
 # Lower the previously overly sparse outer branch leaf pattern by
 # filling actual visible leaf clusters. No random volume outside the voxels.
 for k in range(28+int(min(s,9))*2):
  c=B+rng.uniform(-.225,.225,3);a=rng.normal(size=3);a/=np.linalg.norm(a);b=rng.normal(size=3);b-=a*np.dot(a,b);b/=np.linalg.norm(b);length=rng.uniform(.09,.18);width=length*rng.uniform(.55,.9);i=len(V)
  V.extend([c-a*length*.5,c-b*width*.5,c+a*length*.5,c+b*width*.5]);F.append((i,i+1,i+2,i+3));MI.append(int(rng.integers(6)))
me=bpy.data.meshes.new('908 voxel-guided leaf clusters');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('880 908 voxel-guided supplementary canopy',me);bpy.context.collection.objects.link(o)
for m in mats:me.materials.append(m)
for f,i in zip(me.polygons,MI):f.material_index=i
rep={'corroboratedOccupiedCrownVoxels':int(mask.sum()),'physicalSupplementaryLeafFaces':len(F),'sourceCenters':len(C),'limits':'Additional foliage inferred within 45cm measured voxels; exact leaves not scanned. Requires same 194/229 independent actual comparisons.'};(d/'scene-908-public.json').write_text(json.dumps(rep,indent=2));print('908',rep,flush=True)
