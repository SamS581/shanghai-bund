"""Reproject source-only training photographs onto physically located
multiview-qualified vegetation cells, reject source disagreement and nearer
occlusion. Colors are observed dusk appearance, not pure albedo."""
import numpy as np,json,zipfile,io,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-future-canopy-corroborated-private.npz');V=D['world'];W=V[:,[0,2,1]]*[1,1,-1]
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=np.array([q['cameraLocalM']for q in P]);ids=[i for i in range(80,len(P))if P[i]['role']=='train'];cols=[];valids=[];ds=[]
for j in ids:
 q=P[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;sem=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];dep=dep.reshape(dh,dw);ray=W-C[j];dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[:,None],1e-8);l=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-l[:,0],l[:,2]);e=np.arcsin(np.clip(l[:,1],-1,1));uv=np.c_[theta/(2*np.pi)+.5,.5-e/np.pi];h,w=im.shape[:2];x=uv[:,0]*w-.5;y=np.clip(uv[:,1]*h-.5,0,h-1);col=np.column_stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)])
 lh,lw=sem.shape;label=sem[np.clip((uv[:,1]*lh).astype(int),0,lh-1),np.minimum((uv[:,0]%1*lw).astype(int),lw-1)];near=dep[np.clip((uv[:,1]*dh).astype(int),0,dh-1),np.minimum((uv[:,0]%1*dw).astype(int),dw-1)];occ=np.isfinite(near)&(near<dist-.9)
 ok=(dist>4)&(dist<42)&(label==8)&(~occ)&(col.mean(1)>.022)&(col.mean(1)<.70);cols.append(col);valids.append(ok);ds.append(dist);print(j,int(ok.sum()),flush=True)
T=np.stack(cols);Q=np.stack(valids);dist=np.stack(ds)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
d=np.mean(abs(T-med),-1);ok=Q&(d<.065);good=ok.sum(0)>=3;nearest=np.argmin(np.where(ok,dist+30*d,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];fallback=np.median(best[good],axis=0);best[~good]=fallback
np.savez_compressed(R/'original-corridor-future-canopy-colored-voxels-private.npz',world=V,counts=D['counts'],views=D['views'],station=D['station'],lateral=D['lateral'],heightAboveSourceCamera=D['heightAboveSourceCamera'],color=np.uint8(np.clip(best*255,0,255)),supported=good)
out=dict(cells=len(V),corroboratedColorCells=int(good.sum()),supportedFraction=float(good.mean()),fallbackMedianRGB=fallback.tolist(),limits='Observed source-surface foliage colors, ≥3 agreeing semantic and unoccluded training photographs. Fallback only for unobserved cell color, not measured.') 
(R/'original-corridor-future-canopy-color-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
