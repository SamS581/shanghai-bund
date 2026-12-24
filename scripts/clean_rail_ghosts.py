"""Remove static ghost fragments in the known unobstructed river-side
walkway and separately modeled rail/lamp corridor. Geometry-based cleanup,
not a measured replacement or removal of all moving people."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from photoreal_ply import import_ply,export_ply
from build_route_native_pavement import plane
KEYS=['means','scales','quats','opacities','sh']
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('route',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);m=json.load(open(a.scene/'scene-manifest.json'));r=json.load(open(a.route));g=m['pavement'];path=np.array(m['splat']['routePointsM']);path=path[path[:,2].argsort()];records=[]
 for t in m['splat']['tiles']:
  if t['kind']!='near':continue
  p=a.scene/t['file'];tmp=a.out/'temp-import.npz';import_ply(p,tmp)
  with np.load(tmp) as f:d={k:f[k].copy() for k in KEYS}
  P=d['means']+np.array(t['originM']);x,y,z=P.T;cx=np.interp(z,path[:,2],path[:,0]);h=y-plane(x,z,g)
  old=11.8+(z+63.9)*.045;north=r['rail']['xAtZMinus64']+r['rail']['dxDz']*(z+64);b=np.clip((-z-58)/14,0,1);b=b*b*(3-2*b);edge=old*(1-b)+north*b
  for key in ['railNorthExtension','railExtension']:
   ns=r[key]['nodes'];sel=z<ns[-1]['zM'] if key=='railNorthExtension' else z>12;edge[sel]=cx[sel]+np.maximum(3.5,np.interp(z[sel],[q['zM'] for q in ns],[q['offsetM'] for q in ns]))
  # Observed pavement alpha is direct training evidence that a point stands
  # on the walkable stone strip, not an inferred planted area.
  observed=np.zeros(len(x),bool)
  for q in g['tiles']:
   x0,z0,x1,z1=q['boundsXZ'];ix=np.flatnonzero((x>=x0)&(x<x1)&(z>=z0)&(z<z1))
   if not len(ix):continue
   im=np.array(Image.open(a.scene/q['file']).convert('RGBA'))[...,3];u=np.floor((x[ix]-x0)/q['texelM']).astype(int);v=np.floor((z[ix]-z0)/q['texelM']).astype(int);observed[ix]=im[v.clip(0,im.shape[0]-1),u.clip(0,im.shape[1]-1)]>250
  # The actual train panoramas show no permanent trees along the upper
  # riverside rail. Rail, piers and lamps are independently modeled;
  # clear transient projected fragments in that narrow geographic zone.
  river=(x>edge-.8)&(x<edge+45)&(h<5.0)&(h>-.65)
  pavement=(x>cx+.75)&(x<edge+.2)&(h>.09)&(h<2.6)&observed
  reject=river|pavement
  # Suppress the long covariance tails of surviving fragments in the narrow
  # 1m band before the known river-side clear zone, not the historic city.
  scale=np.exp(d['scales']);rot=Rotation.from_quat(d['quats'][:,[1,2,3,0]]).as_matrix();rx=np.sqrt(np.sum((rot[:,0,:]*scale)**2,axis=1));bound=np.where(observed,cx+.75,edge-.8);over=(x<bound)&(x+2.5*rx>bound)&(h>.12)&(h<2.6)&~reject
  fact=np.clip((bound-x)/np.maximum(2.5*rx,1e-8),.25,1);d['scales'][over]+=np.log(fact[over,None])
  keep=~reject;out={k:v[keep] for k,v in d.items()};name=t['file'];np.savez_compressed(a.out/'temp-export.npz',**out,step=np.array(0));export_ply(a.out/'temp-export.npz',a.out/name)
  rec={'tile':t['id'],'pointsBefore':len(P),'removedNearRail':int(river.sum()),'removedOverObservedPaving':int((pavement&~river).sum()),'covarianceShrunk':int(over.sum()),'pointsAfter':int(keep.sum()),'limits':'Clear documented walking/rail strip of learned ghost fragments. Excludes some visible transient objects, not semantic ground truth.'};records.append(rec);print(rec,flush=True)
 (a.out/'report.json').write_text(json.dumps(records,indent=2));(a.out/'temp-import.npz').unlink();(a.out/'temp-export.npz').unlink()
if __name__=='__main__':main()
