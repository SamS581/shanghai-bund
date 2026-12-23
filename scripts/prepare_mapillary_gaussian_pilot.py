"""Prepare a calibrated *western* sector for actual differentiable Gaussian
optimization. The ten existing training positions provide image crops and
stereo initialization; the three entire holdout photos are separate and
never included in the training package. Frozen provider poses shared prior.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np, cv2
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont
def project(v,w,h):
    d=np.linalg.norm(v,axis=-1);return ((np.arctan2(v[...,0],-v[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
def crop(p,root,size,dir):
    C=np.array(p['cameraLocalM'],np.float32);R=np.array(p['rotationCameraToWorld'],np.float32)
    d=np.array(dir,np.float32);d/=np.linalg.norm(d);right=np.cross(d,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,d);camera=np.stack([right,-up,d]).astype(np.float32)
    f=size/2/np.tan(np.deg2rad(44));x,y=np.meshgrid((np.arange(size,dtype=np.float32)+.5-size/2)/f,(np.arange(size,dtype=np.float32)+.5-size/2)/f)
    world=d+x[...,None]*right-y[...,None]*up;world/=np.linalg.norm(world,axis=-1,keepdims=True)
    q=world@R;rgb=np.array(Image.open(root/(p['id']+'-rgb.webp')).convert('RGB'));lab=np.array(Image.open(root/(p['id']+'-labels.png')))
    u,v=project(q,rgb.shape[1],rgb.shape[0]);im=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);u1,v1=project(q,lab.shape[1],lab.shape[0]);label=cv2.remap(lab,u1,v1,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
    dynamic=cv2.dilate(np.uint8((label>=11)&(label<=18)),np.ones((7,7),np.uint8))>0
    static=np.isin(label,[2,3,4,5,6,7,8])&~dynamic
    sky=((label==10)&(world[...,1]>.035));sky=cv2.erode(np.uint8(sky),np.ones((5,5),np.uint8));return im,static.astype(np.uint8),world,C,camera,np.float32(f),q,sky
def seed_points(root,fine,train,plane,max_points):
    P=[];colors=[];sources=[];agree=[]
    for i,p in enumerate(train):
        id=p['id'];a=np.load(fine/(id+'-fine.npz'));v=a['world'];lab=a['lab'];h=v[...,1]-(plane[0]*v[...,0]+plane[1]*v[...,2]+plane[2])
        ok=a['valid']&np.isin(lab,[2,3,4,5,6,7,8])&(v[...,0]<-.75)&(v[...,0]>-170)&(v[...,2]>-140)&(v[...,2]<45)&(h>.22)&(h<105)
        rgb=np.array(Image.open(root/(id+'-rgb.webp')).convert('RGB'));rgb=cv2.resize(rgb,(v.shape[1],v.shape[0]),interpolation=cv2.INTER_AREA)
        P.append(v[ok]);colors.append(rgb[ok]);sources.append(np.full(ok.sum(),i));agree.append(a['agree'][ok])
    P=np.concatenate(P).astype(np.float32);RGB=np.concatenate(colors).astype(np.float32)/255;S=np.concatenate(sources);A=np.concatenate(agree)
    outp=[];outc=[];outa=[];outn=[]
    for low,hi,voxel in [(0,25,.105),(25,65,.22),(65,180,.43)]:
        mask=(-P[:,0]>=low)&(-P[:,0]<hi);q=P[mask];rgb=RGB[mask];s=S[mask];a=A[mask]
        keys,ix=np.unique(np.floor(q/voxel).astype(np.int32),axis=0,return_inverse=True);N=len(keys);n=np.bincount(ix,minlength=N);src=np.zeros(N,np.uint16);np.bitwise_or.at(src,ix,np.uint16(1)<<s.astype(np.uint16));nv=np.array([int(x).bit_count() for x in src]);ag=np.bincount(ix,weights=(a>=2),minlength=N)
        keep=(nv>=2)|(ag>=1)|(n>=3)
        m=np.stack([np.bincount(ix,weights=q[:,k],minlength=N)/n for k in range(3)],axis=1)
        c=np.stack([np.bincount(ix,weights=rgb[:,k],minlength=N)/n for k in range(3)],axis=1)
        outp.append(m[keep]);outc.append(c[keep]);outa.append(nv[keep]);outn.append(n[keep])
    P0=np.concatenate(outp).astype(np.float32);RGB0=np.concatenate(outc).astype(np.float32);V=np.concatenate(outa);N=np.concatenate(outn)
    # Stratify by depth so that far building points remain represented.
    rng=np.random.default_rng(2026)
    if len(P0)>max_points:
        weight=(.8+np.sqrt(V))*(.7+np.sqrt(np.minimum(N,8)))/np.maximum(1,(-P0[:,0]/35))**.25;idx=rng.choice(len(P0),max_points,replace=False,p=weight/weight.sum())
        P0=P0[idx];RGB0=RGB0[idx];V=V[idx]
    tree=cKDTree(P0);dist,ix=tree.query(P0,k=9);neighbors=P0[ix]-P0[:,None]
    cov=np.einsum('nki,nkj->nij',neighbors,neighbors)/8
    val,axes=np.linalg.eigh(cov);axes=axes.astype(np.float32)
    # Descending eigendirections: tangent, tangent, normal. Correct handedness.
    axes=axes[:,:,::-1].copy();axes[:,:,2]*=np.sign(np.linalg.det(axes))[:,None]
    local=np.clip(dist[:,5]*.65,np.where(P0[:,0]>-25,.035,.08),np.where(P0[:,0]>-25,.18,.52))
    s1=local; s2=np.clip(np.sqrt(np.maximum(val[:,1],1e-6))/np.sqrt(np.maximum(val[:,2],1e-6))*local,.55*local,local)
    s3=np.clip(np.sqrt(np.maximum(val[:,0],1e-7))*.75,.13*local,.43*local)
    scale=np.stack([s1,s2,s3],axis=1).astype(np.float32)
    return P0,RGB0,axes,scale,V,{'inputSamples':int(sum(len(p) for p in outp)),'seedCount':len(P0),'multiSourceVoxels':int((V>=2).sum())}
def coverage(P,C,M,f,size):
    v=(P-C)@M.T;z=v[:,2];xy=v[:,:2]*f/np.maximum(z[:,None],.1)+size/2-.5;xy=np.rint(xy).astype(int);good=(z>.3)&(xy[:,0]>=0)&(xy[:,0]<size)&(xy[:,1]>=0)&(xy[:,1]<size);m=np.zeros((size,size),np.uint8);m[xy[good,1],xy[good,0]]=1
    return cv2.dilate(m,np.ones((7,7),np.uint8))
def prepare(root,fine,out,size,max_points,plane):
    poses=json.load(open(root/'poses.json'))['poses'];train=[p for p in poses if p['role']=='train'];held=[p for p in poses if p['role']=='holdout'];assert len(train)==10 and len(held)==3
    P,c,axes,scale,V,stats=seed_points(root,fine,train,plane,max_points);direction=[-1.,-.055,.04];ds=out/'train';ds.mkdir(exist_ok=True,parents=True);ev=out/'heldout';ev.mkdir(exist_ok=True)
    np.savez_compressed(ds/'initial.npz',xyz=P,color=c,axes=axes,scale=scale,sourceCount=V)
    rows=[];evalrows=[]
    for p in train+held:
        img,mask,world,C,M,f,q,sky=crop(p,root,size,direction);cover=coverage(P,C,M,f,size);m=(mask>0)&(cover>0)
        folder=ds if p['role']=='train' else ev;id=p['id'];Image.fromarray(img).save(folder/(id+'-color.png'));Image.fromarray(np.uint8(mask*255)).save(folder/(id+'-static.png'));Image.fromarray(np.uint8(m)*255).save(folder/(id+'-fit.png'));Image.fromarray(sky*255).save(folder/(id+'-sky.png'))
        row={'id':id,'role':p['role'],'C':C.tolist(),'rotationWorldToCamera':M.tolist(),'focal':float(f),'size':size,'directionWorld':direction,'staticPixels':int(mask.sum()),'seedSupportedPixels':int(m.sum())}
        # Depth supervision only from actual training stereo. Never inspect a
        # holdout depth map. Use perspective-forward metric depth.
        if p['role']=='train':
            d=np.load(fine/(id+'-fine.npz'));u,v=project(q,d['depth'].shape[1],d['depth'].shape[0]);dep=cv2.remap(d['depth'],u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=cv2.remap(np.uint8(d['valid']),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
            dep=dep*(world@M[2]);valid&=m&(dep>.3);np.savez_compressed(folder/(id+'-depth.npz'),depth=dep.astype(np.float32),valid=valid);row['supervisedDepthPixels']=int(valid.sum());rows.append(row)
        else:evalrows.append(row)
    report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, 20 November 2026','directionWorld':direction,'resolution':size,'fovVerticalDeg':88,'seed':stats,'train':rows,'heldoutCameras':[ {k:v for k,v in r.items() if k not in ('staticPixels','seedSupportedPixels')} for r in evalrows],'limits':'Western-sector test only; static labels imperfect; images and stereo initial points from training positions, no holdout colors/depth/features. Provider pose prior shared, not independent survey. Whole-photo holdout evaluation lives separately.'}
    (ds/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');(ev/'manifest.json').write_text(json.dumps({'views':evalrows,'source':report['source']},indent=2)+'\n')
    print(json.dumps({'seed':stats,'train':[(r['id'],r['seedSupportedPixels'],r['staticPixels'],r['supervisedDepthPixels']) for r in rows],'heldout':[(r['id'],r['seedSupportedPixels'],r['staticPixels']) for r in evalrows]},indent=2))
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('ground',type=Path);p.add_argument('out',type=Path);p.add_argument('--size',type=int,default=384);p.add_argument('--max-points',type=int,default=36000);a=p.parse_args();cv2.setNumThreads(2);a.out.mkdir(exist_ok=True,parents=True)
    prepare(a.prepared,a.fine,a.out,a.size,a.max_points,json.load(open(a.ground))['planeYXZ'])
if __name__=='__main__':main()
