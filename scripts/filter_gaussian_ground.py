"""Remove only Gaussian centers close to the observed pavement plane.
Preserves original PLY bytes for unremoved records; no appearance invented.
The textured floor must be displayed with the filtered PLY, otherwise holes appear.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser()
for k in ['ply','atlas','atlas_manifest','capture_manifest','output']:p.add_argument(k,type=Path)
p.add_argument('--band',type=float,default=.18);a=p.parse_args()
g=json.loads(a.atlas_manifest.read_text());m=json.loads(a.capture_manifest.read_text())
origin=np.array(m['worldOriginM']);A,B,C=g['planeYXZ'];x0,z0,x1,z1=g['boundsXZ'];texel=g['texelM']
alpha=np.array(Image.open(a.atlas).convert('RGBA'))[:,:,3]
with a.ply.open('rb') as f:
    lines=[]
    while True:
        s=f.readline()
        if not s:raise ValueError('bad PLY')
        lines.append(s)
        if s.strip()==b'end_header':break
    n=int(next(s.split()[-1] for s in lines if s.startswith(b'element vertex ')))
    names=[s.decode().split()[-1] for s in lines if s.startswith(b'property float ')]
    assert b'format binary_little_endian 1.0' in b''.join(lines)
    records=np.fromfile(f,dtype='<f4').reshape(n,len(names))
xyz=records[:,[names.index(s) for s in 'xyz']]+origin
u=np.floor((xyz[:,0]-x0)/texel).astype(np.int64);v=np.floor((xyz[:,2]-z0)/texel).astype(np.int64)
inside=(u>=1)&(u<alpha.shape[1]-1)&(v>=1)&(v<alpha.shape[0]-1)
ids=np.flatnonzero(inside)
# Require an interior, fully observed 3x3 neighborhood (no erosion into missing areas).
inside[ids]=np.logical_and.reduce([alpha[v[ids]+dv,u[ids]+du]==255 for dv in [-1,0,1] for du in [-1,0,1]])
dy=xyz[:,1]-(A*xyz[:,0]+B*xyz[:,2]+C)
remove=inside&(np.abs(dy)<=a.band)
with a.output.open('wb') as f:
    for s in lines:f.write(f'element vertex {n-int(remove.sum())}\n'.encode() if s.startswith(b'element vertex ') else s)
    records[~remove].tofile(f)
print(json.dumps({'input':n,'kept':int((~remove).sum()),'removed':int(remove.sum()),'bandM':a.band,'source':str(a.ply.name),'limits':'Center-based classification, not object segmentation. Use only with observed atlas surface.'}))
