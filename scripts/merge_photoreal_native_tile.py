"""Replace only a disjoint route tile core with higher-resolution trained
near-field splats, preserving neighboring tiles and conservative fixture
exclusions. Keep old geometry outside the new field's measured spatial support.
The independent whole-photo holdout benchmark uses frozen near-alpha masks.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
import train_photoreal_adaptive as base
KEYS=['means','scales','quats','opacities','sh']
def load_ply(p,tmp):
 if not tmp.exists():import_ply(p,tmp)
 with np.load(tmp) as x:return {k:x[k] for k in KEYS}
def concatenate(parts):return {k:np.concatenate([p[k] for p in parts]) for k in KEYS}
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('dataset',type=Path);p.add_argument('route',type=Path);p.add_argument('out',type=Path);p.add_argument('--tile',type=int,required=True);p.add_argument('--new',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 m=json.load(open(a.scene/'scene-manifest.json'));ds=json.load(open(a.dataset/'manifest.json'));r=json.load(open(a.route));O=np.array(ds['worldOriginM']);origin=np.array(m['splat']['sceneOriginM']);path=np.array(m['splat']['routePointsM']);tree=cKDTree(path[:,::2]);tiles=[t for t in m['splat']['tiles'] if t['kind']=='near'];core=tiles[a.tile];lo,hi=core['coreZ'];neighbors=tiles[max(0,a.tile-1):a.tile+2]
 old=[];oldCore=None
 for t in neighbors:
  d=load_ply(a.scene/t['file'],a.out/(t['id']+'.npz'));d['means']=(d['means']+np.array(t['originM'])-O).astype(np.float32)
  if t['id']==core['id']:oldCore=d
  else:old.append(d)
 orig=concatenate(old+[oldCore]);np.savez_compressed(a.out/'baseline.npz',**orig,step=np.array(0))
 if not a.new:return
 n=load_ply(a.new,a.out/'new-native.npz');P=n['means']+O;x,y,z=P.T;g=r['ground'];A,B,C=g['planeYXZ'];floor=A*x+B*z+C
 for b in g.get('planeBands',[]):
  A,B,C=b['planeYXZ'];l,h=b['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);floor=(1-t)*floor+t*(A*x+B*z+C)
 height=y-floor;cx=np.interp(z,path[:,2],path[:,0]);oldEdge=11.8+(z+63.9)*.045;north=r['rail']['xAtZMinus64']+r['rail']['dxDz']*(z+64);t=np.clip((-z-58)/14,0,1);t=t*t*(3-2*t);edge=oldEdge*(1-t)+north*t
 for key in ['railNorthExtension','railExtension']:
  nodes=r[key]['nodes'];sel=z<nodes[-1]['zM'] if key=='railNorthExtension' else z>12;edge[sel]=cx[sel]+np.maximum(3.5,np.interp(z[sel],[q['zM'] for q in nodes],[q['offsetM'] for q in nodes]))
 d=tree.query(P[:,::2],workers=4)[0];op=1/(1+np.exp(-np.clip(n['opacities'],-20,20)))
 # Actual scene uses modeled rail and lamps, and the separately measured
 # pavement. Reject far skyline and near fragments that duplicate them.
 ownership=(z>=lo if a.tile>0 else np.ones(len(z),bool))&(z<hi if a.tile<len(tiles)-1 else np.ones(len(z),bool))
 keep=ownership&(d<140)&(height>-.6)&(abs(height)>.18)&(x<edge-.85)&~((x>cx+1.5)&(height>2.4)&(x<edge+4))&(op>.018)
 new={k:v[keep] for k,v in n.items()};assert len(new['means'])>1000
 # Preserve old core points in genuinely unrelated regions, while avoiding
 # overlapping old splats within the new learned support.
 oldW=oldCore['means']+O;dist=tree.query(oldW[:,::2],workers=4)[0];gap=cKDTree(new['means']).query(oldCore['means'],workers=4)[0];preserve=gap>np.maximum(.45,dist*.018)
 retained={k:v[preserve] for k,v in oldCore.items()};newCore=concatenate([new,retained]);merged=concatenate(old+[newCore]);np.savez_compressed(a.out/'candidate.npz',**merged,step=np.array(0))
 newCore['means']=(newCore['means']+O-origin).astype(np.float32);np.savez_compressed(a.out/'merged-core.npz',**newCore,step=np.array(0));export_ply(a.out/'merged-core.npz',a.out/core['file'])
 report={'tile':core['id'],'coreZ':core['coreZ'],'newFull':len(n['means']),'newOwnedNear':len(new['means']),'previousCore':len(oldCore['means']),'retainedOldOutsideNewSupport':int(preserve.sum()),'newCore':len(newCore['means']),'baselineLocalNear':len(orig['means']),'candidateLocalNear':len(merged['means']),'originM':origin.tolist(),'limits':'Disjoint world longitudinal ownership. Geometry filtered to exclude ground, far sky and physical rail/lamps. Retain old unsupported neighborhoods by center-distance heuristic. Validate actual off-axis views before defaulting.'};(a.out/'merge-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
