"""Target the visibly under-dense central historic-front canopy. Build fine
training-only measured 3D voxel evidence with semantic and independent camera
gates, avoiding unobserved free space. Whole-photo holdouts reserved."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'central-canopy-703';out.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -20<q['cameraLocalM'][2]<175];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
P=[];cam=[]
for i,q in enumerate(poses):
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));h,w=d['shape'];idx=d['index'];v,u=np.divmod(idx,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=(ray@np.array(q['rotationCameraToWorld']).T)*d['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));l=L[np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1),np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1)]
 # Avoid walking envelope and pedestrian-level foliage. No new unsupported trees.
 sel=(l==8)&(d['agree']>=1)&(X[:,0]>-48)&(X[:,0]<np.interp(X[:,2],E[:,0],E[:,1])-4.2)&(X[:,1]>1.8)&(X[:,1]<19)&(X[:,2]>20)&(X[:,2]<145)&(d['depth']<45)
 P.append(X[sel]);cam.append(np.full(sel.sum(),i,dtype='i4'))
P=np.concatenate(P);cam=np.concatenate(cam);print('raw foliage depth',len(P),flush=True)
# Quantize actual points to 0.55m 3D cells, then count independent cameras
# in a 0.78m Euclidean neighborhood, rather than filling broad cylinders.
pitch=.55;vox=np.unique(np.floor(P/pitch).astype('i4'),axis=0);V=(vox+.5)*pitch;tree=cKDTree(P);neighbors=tree.query_ball_point(V,.78);support=np.array([len(np.unique(cam[j])) for j in neighbors]);V=V[support>=3];support=support[support>=3]
print('independently supported centers',len(V),flush=True)
# Training silhouette/collision audit. Vegetation label samples provide support;
# rays through known sky or free-space depth contradict proposed proxy voxels.
veg=np.zeros(len(V),int);bad=np.zeros(len(V),int);visible=np.zeros(len(V),int)
for q in poses:
 id=q['id'];C=np.array(q['cameraLocalM']);Y=(V-C)@np.array(q['rotationCameraToWorld']);dist=np.linalg.norm(Y,axis=1);lon=(np.arctan2(Y[:,0],-Y[:,2])%(2*np.pi))/(2*np.pi);lat=.5-np.arcsin(Y[:,1]/dist)/np.pi
 L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));lv=np.clip((lat*L.shape[0]).astype(int),0,L.shape[0]-1);lu=(lon*L.shape[1]).astype(int)%L.shape[1];sem=L[lv,lu]
 near=dist<40.;veg+=near&(sem==8);bad+=near&(sem==10)
 # Sparse depth nearest projection within 2.5 pixels, no assumptions beyond.
 d=np.load(Path('capture/depth')/(id+'.npz'));h,w=d['shape'];idx=d['index'];dd=np.full(h*w,np.inf,'f4');dd[idx]=d['depth'];dd=dd.reshape(h,w);dm=cv2.erode(dd,np.ones((5,5),'u1'));vv=np.clip((lat*h).astype(int),0,h-1);uu=(lon*w).astype(int)%w;z=dm[vv,uu]
 bad+=near&(np.isfinite(z))&(z>dist+1.25)&(sem!=8)&(sem!=255)
 visible+=near
keep=(veg>=5)&(bad<=1)&(visible>=6);V=V[keep];support=support[keep];veg=veg[keep];bad=bad[keep]
prior=np.load(p/'measured-leaf-clusters-482.npz')['positions'];d0=cKDTree(prior).query(V)[0]
# Additional clusters only where the old measured point set lacks centers.
# Two independent positions can be closer than one twig radius; prevent
# unlimited overlap. Deterministic 0.55m cells, max 3000 for prototype.
keep=d0>.48;V=V[keep];support=support[keep];veg=veg[keep];bad=bad[keep];d0=d0[keep]
order=np.argsort(-(support+.15*veg));order=order[:4000];V=V[order];support=support[order];veg=veg[order];bad=bad[order]
np.savez_compressed(out/'dense-canopy-candidates-private.npz',positions=V,support=support,silhouetteVeg=veg,contradiction=bad)
report={'trainingCameras':len(poses),'rawActualVegetationDepthPoints':len(P),'candidateAdditionalClusters':len(V),'voxelPitchM':pitch,'minimumIndependentDepthCameras':3,'minimumVegLabelViews':5,'maxContradictoryViews':1,'medianCameraDepthSupport':float(np.median(support)) if len(V) else None,'limits':'Training-only observed 3D depth neighborhoods and conservative silhouette votes, outside walking envelope; local canopy gaps may still be unobserved. Actual botanical model and heldout rendering required.'};(out/'fit-report-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
