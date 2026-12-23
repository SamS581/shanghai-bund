"""Fit the dominant stone wall and establish canonical sculpture axes."""
import sys,json
from pathlib import Path
import pycolmap as c,numpy as np
root=Path(sys.argv[1]);r=c.Reconstruction(sys.argv[2]);a=np.load(root/'lion-points.npz');bg=a['background'];o=a['object'];C=a['camera'];ims=sorted([im for im in r.images.values() if im.has_pose],key=lambda im:im.name)
up=np.mean([-im.cam_from_world().rotation.matrix()[1] for im in ims],axis=0);up/=np.linalg.norm(up)
q=bg[np.linalg.norm(bg-np.median(o,0),axis=1)<15];rng=np.random.default_rng(2026);best=None
for _ in range(3000):
 pa,pb,pc=q[rng.choice(len(q),3,replace=False)];n=np.cross(pb-pa,pc-pa);norm=np.linalg.norm(n)
 if norm<.001:continue
 n/=norm
 if abs(n@up)>.2:continue
 d=-n@pa
 if np.median(C@n+d)<0:n=-n;d=-d
 if np.median(o@n+d)<.1:continue
 count=(abs(q@n+d)<.12).sum()
 if best is None or count>best[0]:best=count,n,d
if best is None:raise RuntimeError('No wall fit')
cnt,n,d=best;good=abs(q@n+d)<.12;P=q[good];_,_,v=np.linalg.svd(P-P.mean(0),full_matrices=False);n=v[-1]
if np.median(C@n)<P.mean(0)@n:n=-n
d=-P.mean(0)@n;u=up-n*(up@n);u/=np.linalg.norm(u);right=np.cross(u,n);right/=np.linalg.norm(right);A=np.stack([right,u,n])
json.dump({'axes':A.tolist(),'wall_normal':n.tolist(),'wall_offset':float(d),'inliers':int(good.sum())},open(root/'lion-axes.json','w'))
