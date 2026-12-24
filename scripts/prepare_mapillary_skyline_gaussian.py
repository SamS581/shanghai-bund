"""Long-baseline measured skyline seeds and heldout east crops; no heldout color or depth in training."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial import cKDTree
from prepare_mapillary_gaussian_pilot import coverage
from prepare_mapillary_pilot import project
from reconstruct_mapillary_east_long_baseline import FRONT,RIGHT,UP,W,H,F
def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('stereo',type=Path);p.add_argument('out',type=Path);p.add_argument('--size',type=int,default=640);p.add_argument('--max-points',type=int,default=65000);p.add_argument('--expected-train',type=int,default=23);p.add_argument('--resume',type=Path);a=p.parse_args();cv2.setNumThreads(2)
 d=np.load(a.stereo/'east-points.npz');P=d['xyz'].astype(np.float32);rgb=d['color'].astype(np.float32)/255;s=d['support'];voxel=1.55
 _,ix=np.unique(np.floor(P/voxel).astype(np.int32),axis=0,return_inverse=True);n=np.bincount(ix);V=np.bincount(ix,weights=s,minlength=len(n))/n
 P=np.stack([np.bincount(ix,weights=P[:,k])/n for k in range(3)],axis=1).astype(np.float32);rgb=np.stack([np.bincount(ix,weights=rgb[:,k])/n for k in range(3)],axis=1).astype(np.float32)
 dist,nb=cKDTree(P).query(P,k=9);valid=dist[:,5]<9.5
 if a.resume:valid&=cKDTree(np.load(a.resume)['xyz']).query(P,k=1)[0]>.68
 idx=np.where(valid)[0];rng=np.random.default_rng(2026);weights=(1+np.sqrt(V[idx]))*(.6+np.sqrt(np.minimum(n[idx],8)))
 if len(idx)>a.max_points:idx=rng.choice(idx,a.max_points,False,p=weights/weights.sum())
 neighbors=P[nb[idx]]-P[idx,None];cov=np.einsum('nki,nkj->nij',neighbors,neighbors)/8;val,axes=np.linalg.eigh(cov);axes=axes[:,:,::-1].astype(np.float32).copy();axes[:,:,2]*=np.sign(np.linalg.det(axes))[:,None]
 scale0=np.clip(dist[idx,5]*.66,.68,3.2);scale=np.stack([scale0,np.clip(np.sqrt(np.maximum(val[:,1],1e-4))/np.sqrt(np.maximum(val[:,2],1e-4))*scale0,.55*scale0,scale0),np.clip(np.sqrt(np.maximum(val[:,0],1e-4))*.62,.12*scale0,.42*scale0)],axis=1).astype(np.float32)
 P=P[idx];rgb=rgb[idx];coverP=np.concatenate([np.load(a.resume)['xyz'],P]) if a.resume else P;ds=a.out/'train';ev=a.out/'heldout';ds.mkdir(exist_ok=True,parents=True);ev.mkdir(exist_ok=True)
 np.savez_compressed(ds/'initial.npz',xyz=P,color=rgb,axes=axes,scale=scale)
 size=a.size;f=size/2/np.tan(np.deg2rad(36));XX,YY=np.meshgrid((np.arange(size,dtype=np.float32)+.5-size/2)/f,(np.arange(size,dtype=np.float32)+.5-size/2)/f);world=FRONT+XX[...,None]*RIGHT-YY[...,None]*UP;M=np.stack([RIGHT,-UP,FRONT]).astype(np.float32)
 poses=json.load(open(a.prepared/'poses.json'))['poses'];rows=[];held=[];assert sum(q['role']=='train' for q in poses)==a.expected_train
 for p in poses:
    id=p['id'];C=np.array(p['cameraLocalM'],np.float32);R=np.array(p['rotationCameraToWorld'],np.float32);q=world@R
    photo=np.array(Image.open(a.prepared/(id+'-rgb.webp')).convert('RGB'));lab=np.array(Image.open(a.prepared/(id+'-labels.png')))
    u,v=project(q,photo.shape[1],photo.shape[0]);img=cv2.remap(photo,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);u,v=project(q,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
    dynamic=cv2.dilate(np.uint8((lbl>=11)&(lbl<=18)),np.ones((7,7),np.uint8))>0;static=(lbl==2)&(~dynamic)&(world[...,1]>-.02);fit=static&(coverage(coverP,C,M,f,size)>0);sky=cv2.erode(np.uint8((lbl==10)&(world[...,1]>.03)),np.ones((5,5),np.uint8))
    folder=ds if p['role']=='train' else ev
    for tag,im in [('color',img),('static',static.astype(np.uint8)*255),('fit',fit.astype(np.uint8)*255),('sky',sky*255)]:Image.fromarray(im).save(folder/(id+'-'+tag+'.png'))
    row={'id':id,'role':p['role'],'C':C.tolist(),'rotationWorldToCamera':M.tolist(),'focal':float(f),'size':size,'directionWorld':FRONT.tolist(),'staticPixels':int(static.sum()),'seedSupportedPixels':int(fit.sum())}
    if p['role']=='train':
        path=a.stereo/(id+'-east.npz');dep=np.zeros((size,size),np.float32);valid=np.zeros((size,size),bool)
        if path.exists():
            s0=np.load(path);mx=(XX*F+W/2-.5).astype(np.float32);my=(YY*F+H/2-.5).astype(np.float32);dep=cv2.remap(s0['depth'],mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);valid=(cv2.remap(s0['valid'].astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0)&fit
        np.savez_compressed(folder/(id+'-depth.npz'),depth=dep,valid=valid);row['supervisedDepthPixels']=int(valid.sum());rows.append(row)
    else:held.append(row)
 report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0','resolution':size,'fovVerticalDeg':72,'directionWorld':FRONT.tolist(),'seed':{'longBaselineMeasuredSamples':len(d['xyz']),'voxelM':voxel,'filteredVoxels':int(len(n)),'gaussians':len(coverP),'additionalMeasuredSeeds':len(P),'referenceDepthCrops':sum(r['supervisedDepthPixels']>0 for r in rows)},'train':rows,'heldoutCameras':[{k:v for k,v in r.items() if k not in ('staticPixels','seedSupportedPixels')} for r in held],'limits':'Far skyline only. Original six withheld panoramas excluded, not in training archive. No sky/river/close people trained.'}
 (ds/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');(ev/'manifest.json').write_text(json.dumps({'source':report['source'],'views':held},indent=2)+'\n');print(report['seed'],flush=True);print([(q['id'],q['seedSupportedPixels'],q['staticPixels']) for q in held],flush=True)
if __name__=='__main__':main()
