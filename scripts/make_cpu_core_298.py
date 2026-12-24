import argparse,json,shutil
from pathlib import Path
import numpy as np
from photoreal_ply import export_ply
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('dataset',type=Path);p.add_argument('candidate',type=Path);p.add_argument('out',type=Path);a=p.parse_args();m=json.load(open(a.scene/'Full-scene/scene-manifest.json'));ds=json.load(open(a.dataset/'manifest.json'));t=next(t for t in m['splat']['tiles'] if t['id']=='near-00');n=t['baseKeptPoints'];f=np.load(a.candidate)
b=np.fromfile(a.scene/'Full-scene'/t['baseKeepMask'],np.uint8).astype(bool);h=np.fromfile(a.scene/'Full-scene'/t['historicDuskMask'],np.uint8).astype(bool);assert len(b)==len(h)==t['points'] and b.sum()==n
D={k:f[k][-n:].copy() for k in ['means','scales','quats','opacities','sh']};D['means']=(D['means']+np.array(ds['worldOriginM'])-np.array(t['originM'])).astype(np.float32)
a.out.mkdir(exist_ok=True,parents=True);s=a.out/'Full-scene';s.mkdir(exist_ok=True)
import os
for v in (a.scene/'Full-scene').iterdir():
 if v.name=='scene-manifest.json':continue
 q=s/v.name
 if not q.exists():os.link(v,q)
shutil.copy2(a.scene/'Bund-quality-viewer.html',a.out/'Bund-quality-viewer.html')
np.savez_compressed(a.out/'candidate-core.npz',**D,step=f['step']);export_ply(a.out/'candidate-core.npz',s/'near-00-cpu-refined-298.ply');np.uint8(h[b]).tofile(s/'near-00-cpu-refined-298-historic.bin');t['file']='near-00-cpu-refined-298.ply';t['points']=n;t['historicDuskMask']='near-00-cpu-refined-298-historic.bin';t['historicDuskPoints']=int(h[b].sum());t.pop('baseKeepMask');t.pop('baseKeptPoints');t['quality']='Experimental constrained CPU native field; measured centers unchanged';(s/'scene-manifest.json').write_text(json.dumps(m,indent=2));print(n,t['historicDuskPoints'])
