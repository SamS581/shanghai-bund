"""Compare a new warm-refined tile with the actual v0.292 selected scene.
Keep unrelated legacy neighborhoods and their historic masks. New point
geometry must be train support filtered, then owned by the tile and
outside the open river-side walking strip.
"""
import argparse,json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
K=['means','scales','quats','opacities','sh']
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('dataset',type=Path);p.add_argument('route',type=Path);p.add_argument('output',type=Path);p.add_argument('--tile',type=int,required=True);p.add_argument('--new',type=Path);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
m=json.load(open(a.scene/'scene-manifest.json'));ds=json.load(open(a.dataset/'manifest.json'));route=json.load(open(a.route));O=np.array(ds['worldOriginM']);origin=np.array(m['splat']['sceneOriginM']);path=np.array(m['splat']['routePointsM']);path=path[path[:,2].argsort()];tree=cKDTree(path[:,::2]);tiles=[t for t in m['splat']['tiles'] if t['kind']=='near'];core=tiles[a.tile];lo,hi=core['coreZ'];neighbors=tiles[max(0,a.tile-1):a.tile+2];old=[];historic=[];oldCore=None
def arrs(npz):
 with np.load(npz) as f:return {k:f[k] for k in K}
def concatenate(a):return {k:np.concatenate([q[k] for q in a],axis=0) for k in K}
def save(name,data):np.savez_compressed(a.output/name,**data,step=np.array(0))
for t in neighbors:
 filename=a.output/(t['id']+'-native.npz')
 if not filename.exists():import_ply(a.scene/t['file'],filename)
 d=arrs(filename);d['means']=(d['means']+np.array(t['originM'])-O).astype(np.float32)
 n=len(d['means']);bm=np.fromfile(a.scene/t['baseKeepMask'],np.uint8).astype(bool) if t.get('baseKeepMask') else np.ones(n,bool)
 hm=np.fromfile(a.scene/t['historicDuskMask'],np.uint8).astype(bool) if t.get('historicDuskMask') else bm.copy()
 assert len(bm)==len(hm)==n
 hm&=bm
 if t['id']==core['id']:oldCore=d;oldMask=bm;oldHist=hm
 else:old.append({k:v[bm] for k,v in d.items()});historic.append({k:v[hm] for k,v in d.items()})
save('baseline.npz',concatenate(old+[{k:v[oldMask] for k,v in oldCore.items()}]));save('baseline-historic.npz',concatenate(historic+[{k:v[oldHist] for k,v in oldCore.items()}]))
if not a.new:print('baseline restored',core['id'],int(oldMask.sum()),int(oldHist.sum()));raise SystemExit
n=arrs(a.new);P=n['means']+O;x,y,z=P.T;g=route['ground'];A,B,C=g['planeYXZ'];floor=A*x+B*z+C
for b in g.get('planeBands',[]):
 A,B,C=b['planeYXZ'];l,h=b['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);floor=(1-t)*floor+t*(A*x+B*z+C)
height=y-floor;cx=np.interp(z,path[:,2],path[:,0]);oldEdge=11.8+(z+63.9)*.045;north=route['rail']['xAtZMinus64']+route['rail']['dxDz']*(z+64);t=np.clip((-z-58)/14,0,1);t=t*t*(3-2*t);edge=oldEdge*(1-t)+north*t
for key in ['railNorthExtension','railExtension']:
 nodes=route[key]['nodes'];sel=z<nodes[-1]['zM'] if key=='railNorthExtension' else z>12;edge[sel]=cx[sel]+np.maximum(3.5,np.interp(z[sel],[q['zM'] for q in nodes],[q['offsetM'] for q in nodes]))
d=tree.query(P[:,::2],workers=4)[0];op=1/(1+np.exp(-np.clip(n['opacities'],-20,20)))
ownership=(z>=lo if a.tile>0 else np.ones(len(z),bool))&(z<hi if a.tile<len(tiles)-1 else np.ones(len(z),bool));narrow=(x-cx>-1.0)&(x-cx<np.clip(edge-cx+2.5,5,12.5))&(height>-.8)&(height<4.1)
keep=ownership&(d<140)&(height>-.6)&(abs(height)>.18)&(x<edge-.85)&~((x>cx+1.5)&(height>2.4)&(x<edge+4))&(op>.018)&~narrow
new={k:v[keep] for k,v in n.items()};assert len(new['means'])>1000
# Preserve all valid prior where the trained update lacks close support.
oldW=oldCore['means']+O;dist=tree.query(oldW[:,::2],workers=4)[0];gap=cKDTree(new['means']).query(oldCore['means'],workers=4)[0];retain=oldMask&(gap>np.maximum(.40,dist*.017))
oldData={k:v[retain] for k,v in oldCore.items()};coreData=concatenate([new,oldData]);save('candidate.npz',concatenate(old+[coreData]))
# Use existing validated historic removals to preserve the atlas selection.
# Classify a new record as overlapping only when its nearest previously
# selected point is one expressly excluded in historic mode and within .7m.
oldValid=np.flatnonzero(oldMask);nearest,ix=cKDTree(oldCore['means'][oldValid]).query(new['means'],workers=4);hide=(nearest<.7)&~oldHist[oldValid[ix]];histKeep=np.concatenate([~hide,oldHist[retain]])
save('candidate-historic.npz',concatenate(historic+[{k:v[histKeep] for k,v in coreData.items()}]))
coreData['means']=(coreData['means']+O-origin).astype(np.float32);save('core.npz',coreData);export_ply(a.output/'core.npz',a.output/'near00-refined-295.ply');np.uint8(histKeep).tofile(a.output/'near00-refined-295-historic-mask.bin')
report={'tile':core['id'],'newInput':len(n['means']),'newSupportedOwned':len(new['means']),'oldBaseKept':int(oldMask.sum()),'oldHistoricKept':int(oldHist.sum()),'retainedPrior':int(retain.sum()),'candidateCore':len(coreData['means']),'candidateHistoric':int(histKeep.sum()),'newHistoricExcluded':int(hide.sum()),'limits':'Training mask and geometric pruning, preserve earlier mask classification using nearest validated prior only. Actual independent render quality required before selecting.'};json.dump(report,open(a.output/'report.json','w'),indent=2);print(report)
