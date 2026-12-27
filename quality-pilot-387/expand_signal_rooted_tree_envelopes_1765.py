"""Bounded visual-hull completion around two source-rooted trees.
Distinguish stereo-supported cores from inferred completion; no reserve masks used in construction.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_closing,binary_fill_holes,label
from scipy.spatial import cKDTree,ConvexHull
J=Path('quality-pilot-387/journey-expansion-1493');B=J/'signal-south-rooted-trees-1763';A=J/'signal-south-roadside-canopy-1762';C=J/'signal-south-roadside-wide-1762';O=J/'signal-south-rooted-trees-1765';O.mkdir(exist_ok=True)
a=json.load(open(C/'foliage-camera-public.json'));d=json.load(open(B/'south-rooted-trees-public.json'));cams={x['row']:x for x in a['views']};train=a['train'];reserve=a['reserves']
def project(i,v):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);x=v-c;z=x@f;return np.stack([(q['W']-1)/2+q['F']*(x@r)/z,(q['H']-1)/2-q['F']*(x@u)/z],-1),z
masks={i:np.asarray(Image.open(A/f'mask-{i}-private.png'))>0 for i in train+reserve}
# Dense source masks are foliage color, not complete silhouette; close small holes for hull only.
support={i:binary_closing(masks[i],iterations=5) for i in train}
out={'limits':'Bounded inference, not extra measured stereo: visual hull around measured core, 4/6 source masks, within 3.3m of core, root distance <=4.8m, height range bounded. Leaves and branches modeled. No reserve pixels used for envelope generation.','treeRecords':[]}
roots=np.array([x['forkApproxXYZ']for x in d['treeRecords']])
dx=.5
for k,t in enumerate(d['treeRecords']):
 root=np.array(t['forkApproxXYZ']);D=np.load(B/t['leafSupportPrivateFile']);P=D['P'];lo=np.r_[root[0]-4.8,.25,root[2]-4.8];hi=np.r_[root[0]+4.8,P[:,1].max()+3.,root[2]+4.8]
 X,Y,Z=np.meshgrid(*[np.arange(a,b+.01,dx)for a,b in zip(lo,hi)],indexing='ij');shape=X.shape;V=np.stack([X,Y,Z],-1).reshape(-1,3);dist=cKDTree(P).query(V)[0];rad=np.linalg.norm(V[:,[0,2]]-root[[0,2]],axis=1);distanceBoth=np.linalg.norm(V[:,None,[0,2]]-roots[None,:][:,:,[0,2]],axis=2)
 votes=np.zeros(len(V),np.uint8)
 for i in train:
  uv,z=project(i,V);xy=np.rint(uv).astype(int);valid=(xy[:,0]>=0)&(xy[:,0]<1100)&(xy[:,1]>=0)&(xy[:,1]<850)&(z>0);q=np.flatnonzero(valid);votes[q]+=support[i][xy[q,1],xy[q,0]]
 # Keep distinct crowns assigned to nearest photographed trunk; canopy radius tapers above and below.
 h=(V[:,1]-lo[1])/(hi[1]-lo[1]);radius=4.8*np.sqrt(np.clip(1-((h-.46)/.62)**2,0,1))
 valid=(votes>=4)&(dist<=3.3)&(rad<=radius)&(distanceBoth.argmin(1)==k)
 # Spatial connected components limited to ones which touch a measured core vicinity.
 lab,n=label(valid.reshape(shape));keep=[]
 for i in range(1,n+1):
  j=np.flatnonzero(lab.ravel()==i)
  if len(j)>=30 and dist[j].min()<.85:keep.extend(j.tolist())
 q=V[keep];assert len(q)>len(P)*.6
 # Keep measured original core separately, do not describe inferred additional voxels as measured.
 allP=np.vstack([P,q[cKDTree(P).query(q)[0]>.36]])
 rec=dict(t);rec.update({'originalSupportCount':len(P),'inferredAdditionalCells':int(len(allP)-len(P)),'renderCellCount':len(allP),'inferredSpacingM':dx,'leafSupportPrivateFile':f'tree-{t["name"]}-envelope-private.npz','envelopeBoundsXYZ':[allP.min(0).tolist(),allP.max(0).tolist()]})
 np.savez_compressed(O/rec['leafSupportPrivateFile'],P=allP,spacingM=.5,paletteSRGB=D['paletteSRGB'],originalSupportCount=len(P))
 out['treeRecords'].append(rec)
(O/'south-rooted-trees-public.json').write_text(json.dumps(out,indent=2));print([(x['name'],x['originalSupportCount'],x['inferredAdditionalCells'],x['envelopeBoundsXYZ'])for x in out['treeRecords']])
