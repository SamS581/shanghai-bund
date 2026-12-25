"""Carve generated physical leaves against multiple registered training
panoramas and retain well-supported, spatially variable volumetric density.
No holdout image is read. Sky and depth contradictions veto candidates;
unobserved interior volume is deliberately thinned, not called measured.
"""
import numpy as np,json
from PIL import Image
from scipy.ndimage import minimum_filter, maximum_filter
from pathlib import Path
p=Path('quality-pilot-387');d=p/'north-canopy-606'
layers=[765,775,789]
A=[dict(np.load(d/f'physical-leaf-centers-{k}-private.npz')) for k in layers]
X=np.concatenate([q['positions'] for q in A]);N=len(X);src=np.repeat(layers,[len(q['positions']) for q in A])
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -230<q['cameraLocalM'][2]<-100]
veg=np.zeros(N,'i2');direct=np.zeros(N,'i2');sky=np.zeros(N,'i2');bad=np.zeros(N,'i2');unoc=np.zeros(N,'i2');behind=np.zeros(N,'i2')
for q in poses:
 id=q['id'];C=np.array(q['cameraLocalM']);Y=(X-C)@np.asarray(q['rotationCameraToWorld']);D=np.linalg.norm(Y,axis=1);u=(np.arctan2(Y[:,0],-Y[:,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(Y[:,1]/np.maximum(D,1e-6),-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));L0=L[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]
 # Strict sky interior; one isolated bad semantic sample does not veto.
 S=minimum_filter((L==10).astype(np.uint8),size=3,mode='nearest');S0=S[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]>0
 a=np.load(Path('capture/depth')/(id+'.npz'));h,w=a['shape'];z=np.full(h*w,np.inf,'f4');z[a['index']]=a['depth'];z=z.reshape(h,w)
 zmin=minimum_filter(z,size=3,mode='nearest')
 zz=zmin[np.clip((v*h).astype(int),0,h-1),(u*w).astype(int)%w]
 close=D<45;occ=close & np.isfinite(zz)&(zz<D-1.4)
 visible=close&~occ;unoc+=visible;behind+=occ;veg+=visible&(L0==8)
 direct+=visible&(L0==8)&np.isfinite(zz)&(np.abs(zz-D)<.9)
 sky+=visible&S0
 bad+=visible&np.isfinite(zz)&(zz>D+1.35)&(L0!=8)&(L0!=255)
print('visibility votes computed',N,len(poses),flush=True)
# Preserve direct support at canopy edges; low-information deep cells are
# only inferred fill and sampled sparsely. Spatial variation in leaf density
# follows direct support, not constant voxel occupancy.
rng=np.random.default_rng(810);ratio=veg/np.maximum(unoc,1)
accepted=(sky<=1)&(bad<=1)&((veg>=3)|(direct>=1))&(ratio>.48)
keep_prob=np.where(src==789, np.clip(.13+.16*direct+.15*ratio,.15,.82),np.clip(.50+.22*direct+.19*ratio,.50,1.))
keep=accepted&(rng.random(N)<keep_prob)
Z={}
rows=[]
for k,q in zip(layers,A):
 sel=keep[src==k];idx=src==k
 rows.append({'layer':k,'previousLeaves':int(idx.sum()),'visibilityAccepted':int(accepted[idx].sum()),'retainedLeaves':int(sel.sum()),'skyVeto':int((sky[idx]>1).sum()),'depthVeto':int((bad[idx]>1).sum()),'medianActualDepthSupportKept':float(np.median(direct[idx][sel])) if sel.any() else 0})
 for key,val in q.items():Z.setdefault(key,[]).append(val[sel])
Z={key:np.concatenate(val,axis=0) for key,val in Z.items()}
np.savez_compressed(d/'physical-leaf-centers-810-private.npz',**Z)
np.savez_compressed(d/'leaf-visibility-810-private.npz',src=src,sky=sky,bad=bad,direct=direct,veg=veg,unoc=unoc,keep=keep)
rep={'trainingCameras':len(poses),'layers':rows,'totalRetained':int(keep.sum()),'limits':'Physical leaf positions and forms inferred from observed foliage neighborhoods. Multi-view source semantic/depth carving and density thinning, not actual leaf counts or topology. Independent heldout and translated rendering needed.'}
(d/'leaf-centers-810-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
