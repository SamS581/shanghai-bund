"""Lower plaza tree evidence from actual native training-only semantic
stereo. Unlike prior canopy additions, estimate physically defensible
small-crown limits; compare current model separately and reject uncertain
clusters. No holdout colors/labels used."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.cluster.hierarchy import fclusterdata
from PIL import Image
p=Path('quality-pilot-387');d=p/'south-plaza-tree-audit-876';d.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and 135<q['cameraLocalM'][2]<295];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
P=[];I=[]
for i,q in enumerate(poses):
 f=Path('capture/depth')/(q['id']+'.npz');D=np.load(f);hh,ww=D['shape'];v,u=np.divmod(D['index'],ww);lon=(u+.5)/ww*2*np.pi;lat=(.5-(v+.5)/hh)*np.pi;r=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=r@np.array(q['rotationCameraToWorld']).T*D['depth'][:,None]+q['cameraLocalM']
 L=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));sem=L[np.clip(((v+.5)/hh*L.shape[0]).astype(int),0,L.shape[0]-1),np.clip(((u+.5)/ww*L.shape[1]).astype(int),0,L.shape[1]-1)]
 # Lower broad plaza only: away from walking edge hedge and building-side trees.
 west=np.interp(X[:,2],E[:,0],E[:,1])-8.0
 keep=(sem==8)&(D['agree']>=1)&(X[:,0]>0)&(X[:,0]<west)&(X[:,1]>-2.8)&(X[:,1]<7.5)&(X[:,2]>155)&(X[:,2]<283)&(D['depth']<65)
 P.append(X[keep]);I.append(np.full(keep.sum(),i,'i4'))
P=np.concatenate(P);I=np.concatenate(I);pitch=.45;V=(np.unique(np.floor(P/pitch).astype('i4'),axis=0)+.5)*pitch
nei=cKDTree(P).query_ball_point(V,.68);sup=np.array([len(np.unique(I[j])) for j in nei]);V=V[sup>=3];sup=sup[sup>=3]
# Exact simple spatial groups, crown voxels only above -0.2m (3.2m over
# lower plaza). Distinguish hedge/low vegetation from ornamental trees.
m=V[:,1]>-.2;Q=V[m];S=sup[m]
if len(Q)>1:g=fclusterdata(Q[:,[0,2]],t=2.1,criterion='distance',method='single')
else:g=np.ones(len(Q),int)
rows=[]
for i in np.unique(g):
 A=Q[g==i];s=S[g==i]
 if len(A)<4:continue
 c=np.average(A[:,[0,2]],axis=0,weights=s);neiDist=np.linalg.norm(V[:,[0,2]]-c,axis=1);cloud=V[neiDist<2.4];lo=np.percentile(cloud,5,axis=0);hi=np.percentile(cloud,95,axis=0);rows.append({'cluster':int(i),'weightedCenterXZ':c.tolist(),'crownVoxels':int(len(A)),'allLocalVoxels':int(len(cloud)),'medianCameraSupport':float(np.median(s)),'localBoundsP05P95':np.stack([lo,hi]).tolist(),'highestSupportedY':float(cloud[:,1].max()),'candidateOnly':True})
np.savez_compressed(d/'supported-tree-voxels-877-private.npz',positions=V,support=sup)
rep={'trainingCameras':len(poses),'rawVegetationDepthPoints':len(P),'independentlySupportedVoxels':len(V),'aboveHedgeCrownVoxels':len(Q),'clusters':rows,'limits':'Physical scene lower plaza only; sparse stereo support is not maximum true crown height. No blanket tree removal/scale solely from missing data. Use visible silhouette correspondences and modeled-object matching before change.'}
(d/'tree-evidence-877-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
