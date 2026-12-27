"""Compact the CC0 Poly Haven tree by retaining connected source components.
Preserve all main trunks, larger branches, full sampled connected leaf meshes,
all original UVs, normals, and materials. Not a scan or measured species.
"""
import json,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/cc0-tree-assets-1988/jacaranda-1k/jacaranda_tree_1k.gltf'
j=json.load(open(p));raw=np.memmap(p.parent/j['buffers'][0]['uri'],mode='r',dtype='u1')
def arr(i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']];return np.ndarray((a['count'],{'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]),dtype=dt,buffer=raw,offset=v.get('byteOffset',0)+a.get('byteOffset',0))
rng=np.random.default_rng(1989);out=bytearray();reports=[]
for k,pr in enumerate(j['meshes'][0]['primitives']):
 P=arr(pr['attributes']['POSITION']);f=arr(pr['indices']).reshape(-1,3);n=len(P)
 rows=np.r_[f[:,0],f[:,1]].astype(np.int32);cols=np.r_[f[:,1],f[:,2]].astype(np.int32)
 mat=coo_matrix((np.ones(len(rows),dtype=np.uint8),(rows,cols)),shape=(n,n)).tocsr();cnt,lab=connected_components(mat,directed=False)
 # Use all three edges as needed; assert each face full component.
 assert np.all(lab[f[:,0]]==lab[f[:,1]]) and np.all(lab[f[:,1]]==lab[f[:,2]])
 bmin=np.full((cnt,3),np.inf,dtype=np.float32);bmax=np.full((cnt,3),-np.inf,dtype=np.float32)
 np.minimum.at(bmin,lab,P);np.maximum.at(bmax,lab,P);c=(bmin+bmax)*.5
 extent=np.linalg.norm(bmax-bmin,axis=1)
 if k==0:take=(extent>.8)|(rng.random(cnt)<.18)
 elif k==1:take=np.ones(cnt,dtype=bool)
 else:take=rng.random(cnt)<.20
 keep=take[lab[f[:,0]]];f2=f[keep];selected,inv=np.unique(f2,return_inverse=True)
 for kind,i in list(pr['attributes'].items())+[('INDEX',pr['indices'])]:
  a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
  if kind=='INDEX':a2=inv.astype('<u4').reshape(-1,1)
  else:
   a2=arr(i)[selected].copy()
   if k==2 and kind=='POSITION':
    cc=c[lab[selected]];a2=cc+(a2-cc)*1.65
  while len(out)%4:out+=b'\0'
  v['byteOffset']=len(out);v['byteLength']=a2.nbytes;out+=a2.tobytes();a['count']=len(a2)
  if 'min'in a:a['min']=a2.min(0).tolist();a['max']=a2.max(0).tolist()
 reports.append({'primitive':k,'sourceTriangles':len(f),'selectedTriangles':len(f2),'sourceComponents':int(cnt),'retainedComponents':int(take.sum()),'leafCardScale':1.65 if k==2 else 1.})
 print(reports[-1],flush=True)
j['buffers'][0]['uri']='jacaranda_compact_1989.bin';j['buffers'][0]['byteLength']=len(out)
(p.parent/'jacaranda_compact_1989.bin').write_bytes(out);(p.parent/'jacaranda_compact_1989.gltf').write_text(json.dumps(j))
(p.parent/'jacaranda_compact_1989-public.json').write_text(json.dumps({'source':'https://polyhaven.com/a/jacaranda_tree','license':'CC0','limits':'Representative scaled tree, not measured species. Deterministic connected-component pruning, leaf component scale compensates reduced density. Original UV and materials.','primitives':reports},indent=2))
