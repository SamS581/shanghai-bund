"""Roundtrip standard GraphDECO-style Gaussian PLY and Bund adaptive model NPZ.
No photo bytes or private metadata are embedded; all values are local world coords.
"""
import argparse, json
from pathlib import Path
import numpy as np
def export_ply(src,dst):
    with np.load(src) as f:
        xyz=f['means'];s=f['scales'];q=f['quats'];o=f['opacities'];sh=f['sh']
    n=len(xyz);rest=sh[:,1:,:].transpose(0,2,1).reshape(n,-1)
    names=['x','y','z','nx','ny','nz']+[f'f_dc_{i}' for i in range(3)]+[f'f_rest_{i}' for i in range(rest.shape[1])]+['opacity']+[f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]
    a=np.column_stack([xyz,np.zeros_like(xyz),sh[:,0,:],rest,o,s,q]).astype('<f4')
    assert np.isfinite(a).all()
    head='ply\nformat binary_little_endian 1.0\nelement vertex '+str(n)+'\n'+''.join('property float '+k+'\n' for k in names)+'end_header\n'
    with open(dst,'wb') as f:f.write(head.encode());a.tofile(f)
    return n
def import_ply(src,dst):
    with open(src,'rb') as f:
        lines=[]
        while True:
            v=f.readline().decode('ascii').strip()
            if not v:raise ValueError('bad PLY header')
            lines.append(v)
            if v=='end_header':break
        if lines[1]!='format binary_little_endian 1.0':raise ValueError('Only standard binary float Gaussian PLY')
        n=int(next(v.split()[-1] for v in lines if v.startswith('element vertex ')))
        names=[];active=False
        for v in lines:
            if v.startswith('element '):active=v.startswith('element vertex ')
            if active and v.startswith('property '):
                _,typ,name=v.split();assert typ in ('float','float32'),v;names.append(name)
        a=np.fromfile(f,dtype='<f4',count=n*len(names)).reshape(n,len(names))
    def cols(keys):return a[:,[names.index(k) for k in keys]]
    xyz=cols(['x','y','z']);scale=cols([f'scale_{i}' for i in range(3)])
    quat=cols([f'rot_{i}' for i in range(4)]);o=cols(['opacity'])[:,0]
    dc=cols([f'f_dc_{i}' for i in range(3)])[:,None,:]
    rnames=sorted([k for k in names if k.startswith('f_rest_')],key=lambda k:int(k.rsplit('_',1)[-1]))
    sh=np.concatenate([dc,cols(rnames).reshape(n,3,-1).transpose(0,2,1)],1)
    if sh.shape[1]>9:raise ValueError('The CPU quality renderer currently evaluates through degree 2; train/export with degree 2.')
    sh=np.pad(sh,((0,0),(0,9-sh.shape[1]),(0,0)))
    assert all(np.isfinite(x).all() for x in [xyz,scale,quat,o,sh])
    np.savez_compressed(dst,means=xyz,scales=scale,quats=quat,opacities=o,sh=sh,step=np.array(0),meta=np.array(json.dumps({'imported':str(Path(src).name)})))
    return n
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','import']);p.add_argument('source');p.add_argument('destination');a=p.parse_args()
    print((export_ply if a.mode=='export' else import_ply)(a.source,a.destination),'Gaussian records')
