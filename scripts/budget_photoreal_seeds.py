"""Reduce an already-verified seed cloud for a low-VRAM GPU without using holdouts.
Retain near-field detail preferentially, voxel decimate farther geometry,
and select deterministic representatives. No new geometry or RGB is created.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from augment_photoreal_seeds import read_cloud,write_cloud
def run(source,out,budget):
    source=Path(source);out=Path(out);m=json.load(open(source/'manifest.json'))
    X,RGB=read_cloud(source/'train/sparse/0/points3D.ply');O=np.array(m['worldOriginM'])
    train={r['photoId']:r for r in m['views'] if r['role']=='train'};held={r['photoId'] for r in m['views'] if r['role']=='holdout'};assert not set(train)&held
    C=np.array([r['cameraWorldM'] for r in train.values()])-O;d=cKDTree(C).query(X,k=1,workers=4)[0]
    bands=np.digitize(d,[8,20,45]);voxel=[.055,.085,.145,.23];candidates=[]
    for band,v in enumerate(voxel):
        ix=np.flatnonzero(bands==band);keys=np.floor(X[ix]/v).astype(np.int32)
        _,first=np.unique(keys,axis=0,return_index=True);candidates.append(ix[first])
    rng=np.random.default_rng(20261224);allidx=np.concatenate(candidates)
    if len(allidx)>budget:
        weights=np.array([5.,3.,1.5,1.])[bands[allidx]]
        allidx=rng.choice(allidx,budget,replace=False,p=weights/weights.sum())
    assert len(allidx)<=budget and len(np.unique(allidx))==len(allidx)
    shutil.copytree(source/'train',out/'train')
    write_cloud(out/'train/sparse/0',X[allidx],RGB[allidx])
    report={'fullSeedCount':len(X),'budget':budget,'selected':len(allidx),'distanceBandsM':[0,8,20,45,None],
      'originalBandCounts':np.bincount(bands,minlength=4).tolist(),'selectedBandCounts':np.bincount(bands[allidx],minlength=4).tolist(),
      'voxelM':voxel,'trainPanoramas':len(train),'holdoutsExcluded':len(held),'limits':'Deterministic representative subsampling of existing measured points; near-field priority. No heldout data accessed.'}
    (out/'manifest.json').write_text(json.dumps({**m,'seedPoints':len(allidx)},indent=2));(out/'budget.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('--budget',type=int,default=400000);a=p.parse_args();run(a.source,a.output,a.budget)
