"""Keep exact previously selected local geometry, transfer only bounded
learned color/opacity/scale updates from almost-fixed native GPU export.
Neighbor points, positions, rotations, high SH and historic mask unchanged."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('dataset',type=Path);p.add_argument('base',type=Path);p.add_argument('raw',type=Path);p.add_argument('--tile',default='near-11');a=p.parse_args()
m=json.load(open(a.scene/'scene-manifest.json'));t=next(t for t in m['splat']['tiles'] if t['id']==a.tile);n=t['baseKeptPoints'];keys=['means','scales','quats','opacities','sh'];f=np.load(a.base/'baseline.npz');D={k:f[k].copy() for k in keys};start=len(D['means'])-n;assert start>0
import_ply(a.raw,a.base/'raw.npz');f=np.load(a.base/'raw.npz');raw={k:f[k].copy() for k in keys};x=D['means'][start:];dist,ix=cKDTree(raw['means']).query(x,workers=4);match=dist<.0015
# Reject ambiguous duplicated centers instead of mixing unrelated colors.
_,inverse,cnt=np.unique(ix[match],return_inverse=True,return_counts=True);good=np.flatnonzero(match);match[good[cnt[inverse]>1]]=False;good=np.flatnonzero(match);j=ix[good];assert len(good)>n*.80,(len(good),n)
q0=D['quats'][start+good];q1=raw['quats'][j];q0=q0/np.maximum(np.linalg.norm(q0,axis=1,keepdims=True),1e-9);q1=q1/np.maximum(np.linalg.norm(q1,axis=1,keepdims=True),1e-9);angle=np.degrees(2*np.arccos(np.clip(abs(np.sum(q0*q1,axis=1)),0,1)));sc=np.flatnonzero(angle<5)
# Scale trust region along original quaternion axes; appearance trust region
# identical to the independently measured CPU test.
D['scales'][start+good[sc]]+=np.clip(raw['scales'][j[sc]]-D['scales'][start+good[sc]],-.22,.14)
D['opacities'][start+good]+=np.clip(raw['opacities'][j]-D['opacities'][start+good],-.8,.8)
D['sh'][start+good,0]+=np.clip(raw['sh'][j,0]-D['sh'][start+good,0],-.20,.20)
np.savez_compressed(a.base/'candidate.npz',**D,step=np.array(0))
orig=np.load(a.base/(a.tile+'-native.npz'));bm=np.fromfile(a.scene/t['baseKeepMask'],np.uint8).astype(bool);hm=np.fromfile(a.scene/t['historicDuskMask'],np.uint8).astype(bool);assert bm.sum()==n
core={k:D[k][start:].copy() for k in keys};core['means']=orig['means'][bm].copy();core['quats']=orig['quats'][bm].copy();np.savez_compressed(a.base/'core.npz',**core,step=np.array(0));export_ply(a.base/'core.npz',a.base/(a.tile+'-fixed-update.ply'));np.uint8(hm[bm]).tofile(a.base/(a.tile+'-fixed-historic.bin'))
assert np.array_equal(D['means'],np.load(a.base/'baseline.npz')['means'])
report={'tile':a.tile,'baseCore':n,'rawCount':len(raw['means']),'matchedCore':len(good),'scaleEligible':len(sc),'medianMatchedDistanceM':float(np.median(dist[match])),'maxMatchedDistanceM':float(dist[match].max()),'historicKept':int(hm[bm].sum()),'medianRotationDeltaDeg':float(np.median(angle)),'fixedPositions':True,'fixedQuaternions':True,'fixedNeighborPoints':True,'limits':'Actual training-only almost-fixed native export, gated exact geometry transfer. No positions, rotations, higher harmonics or neighbor records altered; no claim until independent local and integrated holdouts.'};(a.base/'report.json').write_text(json.dumps(report,indent=2));print(report)
