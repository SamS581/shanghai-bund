import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
KEYS=['means','scales','quats','opacities','sh']
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('dataset',type=Path);p.add_argument('merge',type=Path);p.add_argument('filtered',type=Path);p.add_argument('out',type=Path);p.add_argument('--tile',type=int,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
m=json.load(open(a.scene/'scene-manifest.json'));O=np.array(json.load(open(a.dataset/'manifest.json'))['worldOriginM']);origin=np.array(m['splat']['sceneOriginM']);tiles=[t for t in m['splat']['tiles'] if t['kind']=='near'];name=tiles[a.tile]['id'];parts=[]
def load(p):
 with np.load(p) as f:return {k:f[k] for k in KEYS}
for t in tiles[max(0,a.tile-1):a.tile+2]:
 if t['id']==name:continue
 d=load(a.merge/(t['id']+'.npz'));d['means']=(d['means']+np.array(t['originM'])-O).astype(np.float32);parts.append(d)
new=load(a.filtered);old=load(a.merge/(name+'.npz'));old['means']=(old['means']+origin-O).astype(np.float32);new['means']=(new['means']+origin-O).astype(np.float32)
dist=cKDTree(new['means']).query(old['means'],workers=4)[0];near=cKDTree(np.array(m['splat']['routePointsM'])[:,::2]).query((old['means']+O)[:,::2],workers=4)[0];keep=dist>np.maximum(.45,near*.018)
core={k:np.concatenate([new[k],old[k][keep]]) for k in KEYS};whole={k:np.concatenate([*(d[k] for d in parts),core[k]]) for k in KEYS};np.savez_compressed(a.out/'candidate.npz',**whole,step=np.array(0));core['means']=(core['means']+O-origin).astype(np.float32);np.savez_compressed(a.out/'core.npz',**core,step=np.array(0));export_ply(a.out/'core.npz',a.out/(name+'.ply'));rep={'tile':name,'trainingSupportFilteredCore':len(new['means']),'retainedLegacyOutsideFilteredSupport':int(keep.sum()),'finalCore':len(core['means']),'localNeighborhood':len(whole['means'])};(a.out/'report.json').write_text(json.dumps(rep,indent=2));print(rep)
