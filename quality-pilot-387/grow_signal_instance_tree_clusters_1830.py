"""Source-bounded, inferred hierarchical tree topology. Not a measured botanical reconstruction.
Fine evidence from training photographs limits crown extents; no reserve RGB used.
"""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-tree-fine-evidence-1830';O=J/'signal-tree-branch-clusters-1830';O.mkdir(exist_ok=True)
records=[]
for seed,name in [(241,'B'),(272,'A')]:
 rng=np.random.default_rng(seed);s=np.load(A/f'tree-{name}-fine-private.npz');base=s['root'].copy();ground=float(s['groundY']);P=s['P'][s['keep']];votes=s['votes'][s['keep']];dist=s['distanceMeasured'][s['keep']];pal=s['palette'][s['keep']]
 # Correlated botanical clusters, anchored in supported or source-consistent cells.
 key=np.floor((P-base)/.83).astype(int);uniq,inv=np.unique(key,axis=0,return_inverse=True)
 q=[];weights=[];colors=[]
 for i in range(len(uniq)):
  ids=np.flatnonzero(inv==i)
  if len(ids)<7:continue
  pts=P[ids];center=pts.mean(0);j=ids[np.argmin(np.linalg.norm(pts-center,axis=1))];q.append(P[j]);weights.append(float(np.clip((len(ids)/30)**.55,.35,1.25))*(1+.25*(dist[j]<.7)));colors.append(np.median(pal[ids],axis=0))
 q=np.asarray(q);weights=np.array(weights);colors=np.array(colors)
 # De-weight a smoothly varying field to reproduce ventilation channels instead of an almost solid ball.
 X=q-base;field=.5+.25*np.sin(1.32*X[:,0]+.52*X[:,1])+ .23*np.cos(1.18*X[:,2]-.87*X[:,1])
 prob=np.clip(.37+.58*field+.1*(weights>1),.4,1.)
 select=rng.random(len(q))<prob
 q=q[select];weights=weights[select];colors=colors[select]
 # Topology: ground rooted trunk, curved scaffold with outward ascending tips, then space colonization.
 nodes=[np.array([base[0]-.15,ground+.02,base[2]+.06]),base+[-.07,-.8,.05],base];parent=[-1,0,1]
 theta=np.arctan2(q[:,2]-base[2],q[:,0]-base[0]);angles=np.linspace(-np.pi,np.pi,7,endpoint=False)+rng.uniform(-.2,.2,7)
 for i,a in enumerate(angles):
  delta=np.angle(np.exp(1j*(theta-a)));ids=np.flatnonzero(np.abs(delta)<.65)
  if not len(ids):continue
  target=np.average(q[ids],axis=0,weights=weights[ids])
  cur=2;d=target-base
  for step in [.21,.44,.61]:
   pt=base+d*step+np.array([rng.uniform(-.14,.14),rng.uniform(-.18,.18),rng.uniform(-.14,.14)])
   nodes.append(pt);parent.append(cur);cur=len(nodes)-1
 rem=np.ones(len(q),bool)
 # Need each foliage cluster physically connected. Grow toward branch-nearest attractors.
 for step in range(64):
  a=np.asarray(nodes);dist0,ix=cKDTree(a).query(q[rem]);ri=np.flatnonzero(rem)
  rem[ri[dist0<.48]]=False
  active=dist0>=.48
  if not active.any():break
  dirs=q[ri[active]]-a[ix[active]];dirs/=np.linalg.norm(dirs,axis=1)[:,None];nearest=ix[active]
  added=0
  for n in np.unique(nearest):
   if n<2:continue
   ids=nearest==n;vec=dirs[ids].mean(0)+np.array([0,.08,0]);norm=np.linalg.norm(vec)
   if norm<1e-7:continue
   pt=a[n]+vec/norm*.40
   if np.min(np.linalg.norm(a-pt,axis=1))<.13:continue
   nodes.append(pt);parent.append(int(n));added+=1
  if not added or len(nodes)>2300:break
 a=np.asarray(nodes);d,idx=cKDTree(a).query(q)
 for j,(p,n) in enumerate(zip(q,idx)):
  if d[j]>.12:
   nodes.append(p);parent.append(int(n));idx[j]=len(nodes)-1
 # Infer twig radii from downstream leaves with tapered scaffold and a source-rooted trunk.
 nodes=np.asarray(nodes);parent=np.asarray(parent);mass=np.zeros(len(nodes));np.add.at(mass,idx,weights)
 for i in range(len(nodes)-1,0,-1):mass[parent[i]]+=mass[i]
 radii=np.clip(.010+.28*(mass/max(1,mass[0]))**.59,.011,.30);radii[0]=.31
 np.savez_compressed(O/f'tree-{name}-topology-private.npz',nodes=nodes,parent=parent,radii=radii,clusters=q,weights=weights,palette=colors,clusterNode=idx)
 records.append({'name':name,'branchNodes':len(nodes),'crownClusters':len(q),'connectedClusters':int(len(idx)),'medianJoinDistanceBeforeTwigM':float(np.median(d)),'maxJoinDistanceBeforeTwigM':float(d.max()),'inferredLeafCountEstimate':int(np.sum(np.clip(64*weights,24,82)))})
(O/'topology-public.json').write_text(json.dumps({'limits':'Branch paths, radii, fine clusters and leaves are inferred within the source-constrained volume; no botanical species or individual branch measurements claimed. Ten training views only. Source palette is not calibrated reflectance.', 'trees':records},indent=2))
print(records)

