"""Describe the exact browser-side delta for a local mixed-resolution tile.
The unchanged global chunks are reused, not duplicated in the bundle.
"""
import argparse,gzip,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for name in ['base_meta','tile_meta','merge_indices','tile_public','report']:p.add_argument(name,type=Path)
a=p.parse_args();base=json.load(open(a.base_meta));tile=json.load(open(a.tile_meta));i=np.load(a.merge_indices)
assert i.ndim==1 and np.issubdtype(i.dtype,np.integer) and len(np.unique(i))==len(i) and np.all(i>=0) and np.all(i<base['model']['count']) and len(i)<=tile['model']['count']
assert tile['trainingFovDeg']==base['trainingFovDeg'] and tile['kernel']==base['kernel']
assert tile['trainingResolution']>=base['trainingResolution']
a.tile_public.mkdir(exist_ok=True,parents=True);f=a.tile_public/'merge-index.gz';f.write_bytes(gzip.compress(i.astype('<u4').tobytes(),compresslevel=9,mtime=0))
meta={**base,'assetPrefix':tile['assetPrefix'],'strideFloats':26,'indexedTexture':True,'cpuCull':True,'model':{'base':base,'tile':tile,'mergeIndex':f.name,'count':base['model']['count']+tile['model']['count']-len(i)},'limits':'Independent 640px north tile replaces exactly selected 448px base indices; remaining global parameters unchanged and new points appended. Far skyline separate. Not complete scene.'}
a.report.write_text(json.dumps(meta,indent=2)+'\n');print(meta['model']['count'],f.stat().st_size)
