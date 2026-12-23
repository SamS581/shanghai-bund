"""Fit vertical building faces from the calibrated wide-baseline stereo
rather than inventing tower offsets. These are coarse physical estimates,
not architectural survey dimensions. Regions are the original 1100x825
photo overviews. Use the bank north/east intersection; the held-out view
measures consistency, not independent geographic ground truth.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
p=argparse.ArgumentParser();p.add_argument('dense',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
rng=np.random.default_rng(62)
def load(i,poly):
 f=np.load(a.dense/f'dense-{i}.npz');h,w=f['valid'].shape;mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(poly)*[w/1100,h/825]).astype('int32')],255)
 yy,xx=np.where(f['valid']&(mask>0));cam=np.stack([xx,yy,np.ones_like(xx)],axis=1)@np.linalg.inv(f['K']).T*f['depth'][yy,xx,None]
 p=(cam-f['t'])@f['R']@f['A'].T+f['T'];return p
def fit(p):
 p=p[(p[:,1]>3)&(p[:,1]<100)&(p[:,0]>-180)&(p[:,0]<0)];q=p[:,[0,2]];best=None
 for _ in range(1000):
  u,v=q[rng.choice(len(q),2,replace=False)];d=v-u;n=np.array([-d[1],d[0]]);l=np.linalg.norm(n)
  if l<.05:continue
  n/=l;err=abs((q-u)@n);count=np.sum(err<1.2)
  if best is None or count>best[0]:best=(count,err<1.2)
 ok=best[1];_,_,V=np.linalg.svd(q[ok]-q[ok].mean(0),full_matrices=False);n=V[-1];c=q[ok].mean(0);err=abs((q-c)@n);d=V[0]
 qrange=np.percentile((q[ok]-c)@d,[5,95]);return {'inliers':int(ok.sum()),'eligible':len(q),'centerXZ':c.tolist(),'normalXZ':n.tolist(),'extentXZ':(c+qrange[:,None]*d).tolist(),'heightPercentiles':np.percentile(p[ok,1],[5,95]).tolist(),'medianResidualM':float(np.median(err[ok]))}
regions=[
 ('bankEast',9,[(795,130),(864,77),(865,304),(801,333)]),
 ('bankNorth',9,[(872,83),(990,90),(995,195),(871,194)]),
 ('bankNorthCheck',11,[(809,86),(919,88),(922,210),(809,206)]),
 ('peaceNorth',10,[(201,285),(248,302),(250,425),(201,448)]),
 ('peaceNorthCheck',11,[(677,272),(730,285),(727,416),(673,436)]),
 ('peaceEast',10,[(126,292),(198,267),(198,445),(127,472)]),
 ('icbcEast',10,[(345,341),(503,307),(506,407),(348,431)]),
 ('aiaEast',13,[(797,253),(914,219),(989,269),(993,454),(803,459)])
]
fits={}
for name,i,poly in regions:
 f=fit(load(i,poly));fits[name]={'view':i,'polygon':poly,**f};print(name,f['inliers'],f['medianResidualM'],f['centerXZ'])
e,n=fits['bankEast'],fits['bankNorth'];en=np.array(e['normalXZ']);nn=np.array(n['normalXZ']);en*=np.sign(en[0]);nn*=np.sign(nn[1])
corner=np.linalg.solve([en,nn],[en@e['centerXZ'],nn@n['centerXZ']]);axis=np.array([-en[1],en[0]])
# Bounds intentionally conservative: foreground occlusion and incomplete
# coverage imply that west/south limits remain inferred, not fully scanned.
dimensions={'northEastCornerXZ':corner.tolist(),'eastDirectionXZ':en.tolist(),'southDirectionXZ':axis.tolist(),'width':18.2,'depth':18.0,'baseY':48.3,'topY':67.8}
out={'source':'Soramimi 2015 CC BY-SA 4.0; same-source multiview depth','metrics':json.load(open(a.dense/'metrics.json')),'fits':fits,'bankUpperGeometry':dimensions,'warning':'90th-ish facet extents and height are inferred from supported points; no absolute survey. Bank north rotation differs in held-out view; keep an orthogonal main volume, preserve measured corner and roof height; bottom and west/south dimensions are approximate.'}
a.out.write_text(json.dumps(out,indent=2)+'\n')
