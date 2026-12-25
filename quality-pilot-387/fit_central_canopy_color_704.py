"""Training-only native leaf color evidence at actual supported voxel centers.
Do not use withheld image pixels. Label, depth agreement and local visibility
gate each source sample. Color is a relative material cue, not measured albedo."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'central-canopy-703';D=np.load(d/'dense-canopy-candidates-private.npz');V=D['positions'];poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -20<q['cameraLocalM'][2]<175];rows=[];valids=[]
for q in poses:
 id=q['id'];C=np.array(q['cameraLocalM']);Y=(V-C)@np.array(q['rotationCameraToWorld']);dist=np.linalg.norm(Y,axis=1);lon=(np.arctan2(Y[:,0],-Y[:,2])%(2*np.pi))/(2*np.pi);lat=.5-np.arcsin(np.clip(Y[:,1]/dist,-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));lv=np.clip((lat*L.shape[0]).astype(int),0,L.shape[0]-1);lu=(lon*L.shape[1]).astype(int)%L.shape[1];sem=L[lv,lu]
 a=np.load(Path('capture/depth')/(id+'.npz'));h,w=a['shape'];dd=np.full(h*w,np.inf,'f4');dd[a['index']]=a['depth'];dd=dd.reshape(h,w);dm=cv2.erode(dd,np.ones((5,5),'u1'));vv=np.clip((lat*h).astype(int),0,h-1);uu=(lon*w).astype(int)%w;dep=dm[vv,uu]
 valid=(dist<42)&(sem==8)&np.isfinite(dep)&(abs(dep-dist)<np.maximum(1.3,dist*.07))
 # Actual source high resolution, downsample native by a small 3x3 median
 # to reject noise without inventing any unseen leaf detail.
 if not valid.any():continue
 im=np.asarray(Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB'));H,W=im.shape[:2]
 x=np.clip((lon*W).astype(int),1,W-2);y=np.clip((lat*H).astype(int),1,H-2);c=np.median(np.stack([im[y+dy,x+dx] for dy in (-1,0,1) for dx in (-1,0,1)],0),axis=0).astype('f4')/255
 rows.append(np.where(valid[:,None],c,np.nan));valids.append(valid)
A=np.stack(rows);counts=np.isfinite(A[:,:,0]).sum(0);import warnings
with warnings.catch_warnings():warnings.simplefilter('ignore');col=np.nanmedian(A,axis=0)
good=counts>=3;median=np.nanmedian(col[good],axis=0);col=np.where(np.isfinite(col),col,median);lum=col@[.2126,.7152,.0722]
np.savez_compressed(d/'relative-color-704-private.npz',color=col.astype('f4'),count=counts,positions=V)
rep={'candidateCenters':len(V),'sourceCamerasWithColor':len(rows),'centersWithAtLeastThreeDepthGatedColors':int(good.sum()),'medianSourceRGB':median.tolist(),'medianLuminance':float(np.median(lum[good])),'limits':'Actual dusk source color variation, not physical intrinsic albedo; use only relative tint on CC0 3D botanical geometry.'};(d/'color-704-public.json').write_text(json.dumps(rep,indent=2));print(rep)
