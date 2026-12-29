"""Infer bounded shrub interior volumes around corroborated low vegetation
cells. Only occupied station bands with source support; no interpolation
across unobserved gaps. Rounded crown form and interior are modeled."""
import json,numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-third-shrub-colored-voxels-private.npz');p=D['world'];col=D['color'];G=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.asarray(G['vertices']).reshape(-1,31,3);s=np.linspace(G['stationStart'],G['stationEnd'],len(V));E=np.array(json.load(open(R/'original-corridor-third-landward-extension-private.json'))['vertices']).reshape(-1,31,3);dist,ix=cKDTree(V[:,-1,:2]).query(p[:,:2]);ed,ei=cKDTree(E.reshape(-1,3)[:,:2]).query(p[:,:2]);height=p[:,2]-E.reshape(-1,3)[ei,2];qual=(s[ix]>=228)&(height>.45)&(height<1.65)&(dist>1.0)&(dist<5.4)
# Bin by station and across-shore distance, so separate observed rows
# are not merged into solid continuous greenery.
out=[]
for a in np.arange(228,256,1.6):
 for b in (1.,2.8,4.6):
  ids=np.flatnonzero(qual&(s[ix]>=a)&(s[ix]<a+1.6)&(dist>=b)&(dist<b+1.8));n=len(ids)
  if n<4 or np.unique(ix[ids]).size<2:continue
  q=p[ids];cen=np.median(q[:,:2],0);k=int(np.median(ix[ids]));along=V[min(k+3,len(V)-1),15,:2]-V[max(k-3,0),15,:2];along/=np.linalg.norm(along);west=V[k,-1,:2]-V[k,0,:2];west-=along*(west@along);west/=np.linalg.norm(west)
  alongSpread=np.ptp((q[:,:2]-cen)@along);acrossSpread=np.ptp((q[:,:2]-cen)@west);ground=float(np.median(E.reshape(-1,3)[ei[ids],2]));top=float(np.percentile(q[:,2],92))
  h=float(np.clip(top-ground,.8,1.55));rx=float(np.clip(alongSpread*.56+.35,.52,.98));ry=float(np.clip(acrossSpread*.56+.32,.44,.82));rgb=np.median(col[ids],0)/255
  out.append(dict(station=float(np.median(s[ix[ids]])),centerXY=cen.tolist(),groundZ=ground,heightM=h,along=along.tolist(),west=west.tolist(),radiiM=[rx,ry],colorSRGB=rgb.tolist(),sourceCells=n,distinctViewMedian=float(np.median(D['distinctViews'][ids]))))
assert len(out)>=8
(R/'original-corridor-third-shrub-volumes-private.json').write_text(json.dumps(out,indent=2));print('qualified shrub volumes',len(out),'support cells',sum(q['sourceCells'] for q in out),'station interval',min(q['station']for q in out),max(q['station']for q in out))
