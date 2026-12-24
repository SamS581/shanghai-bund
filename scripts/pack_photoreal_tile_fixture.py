"""Package a real model into disjoint spatial tiles for streaming verification.
Same trained Gaussians before and after, no invented imagery, one shared far field.
Production independently trained tiles need explicit cross-tile quality checks.
"""
import argparse,json
from pathlib import Path
import numpy as np
from photoreal_ply import export_ply
def pack(model,manifest,out,subset=0,near_tiles=2):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);m=json.load(open(manifest));origin=np.array(m['worldOriginM'])
    p=np.load(model);keys=['means','scales','quats','opacities','sh'];n=len(p['means'])
    idx=np.arange(n)
    if subset and n>subset:idx=np.random.default_rng(2026).choice(n,subset,replace=False)
    arrays={k:p[k][idx] for k in keys};world=arrays['means']+origin;dist=np.linalg.norm(arrays['means'],axis=1)
    centers=np.array([v['cameraWorldM'] for v in m['views'] if v['role']=='train' and v['heading']==0 and v['pitch']==0])
    lo,hi=centers[:,2].min(),centers[:,2].max();mid=(lo+hi)/2
    far=dist>=135;edges=np.linspace(lo,hi,near_tiles+1);parts=[]
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        mask=~far&(world[:,2]>=a if i>0 else np.ones(len(world),bool))&(world[:,2]<b if i<near_tiles-1 else np.ones(len(world),bool))
        parts.append((f'near-{i:02d}','near',mask,[float(a),float(b)]))
    parts.append(('shared-far','shared',far,None))
    tiles=[]
    for name,kind,mask,core in parts:
        q={k:v[mask].copy() for k,v in arrays.items()}
        # Exercise different local origins, including translation of shared layer.
        offset=np.array([0,0,(float(np.mean(core))-origin[2]) if core else 0],np.float32);q['means']-=offset
        local=np.array(origin)+offset;npz=out/(name+'.npz');np.savez(npz,**q);ply=out/(name+'.ply');export_ply(npz,ply);npz.unlink()
        tiles.append({'id':name,'kind':kind,'coreZ':core,'originM':local.tolist(),'file':ply.name,'points':int(mask.sum())})
    assert sum(t['points'] for t in tiles)==len(idx)
    result={'source':m['source'],'sceneOriginM':origin.tolist(),'routePointsM':centers[np.argsort(centers[:,2])].tolist(),'tiles':tiles,'limits':'Identical Gaussian records partitioned for streaming validation only; not independently trained neighboring tiles.'}
    (out/'tile-manifest.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('manifest');p.add_argument('out');p.add_argument('--subset',type=int,default=0);p.add_argument('--near-tiles',type=int,default=2);a=p.parse_args();pack(a.model,a.manifest,a.out,a.subset,a.near_tiles)
