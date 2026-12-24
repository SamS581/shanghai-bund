"""Native high-resolution calibration export, parallelized by independent panorama.
Identical role split, ray equations, and voxel rule to the original tile exporter.
"""
import argparse,json,struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from prepare_mapillary_pilot import project
from augment_photoreal_seeds import write_cloud

def run(originals,prepared,fine,out,min_z,max_z,N,workers):
    cv2.setNumThreads(1);rows=[q for q in json.load(open(prepared/'poses.json'))['poses'] if min_z<=q['cameraLocalM'][2]<=max_z]
    train=[q for q in rows if q['role']=='train'];held=[q for q in rows if q['role']=='holdout']
    assert train and held and not {q['id'] for q in train}&{q['id'] for q in held}
    origin=np.median([q['cameraLocalM'] for q in train],axis=0);f=N/2/np.tan(np.radians(44));xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f)
    directions=[]
    for heading,pitch in [(i*60,0) for i in range(6)]+[(i*90,-55) for i in range(4)]:
        h,t=np.radians([heading,pitch]);front=np.array([np.cos(t)*np.sin(h),np.sin(t),-np.cos(t)*np.cos(h)]);right=np.array([np.cos(h),0,np.sin(h)]);up=np.cross(right,front);M=np.stack([right,-up,front]);assert abs(np.linalg.det(M)-1)<1e-7
        world=front+xx[...,None]*right+yy[...,None]*(-up);directions.append((heading,pitch,M,world))
    for role in ['train','holdout']:
        for folder in ['images','masks','sparse/0']:(out/role/folder).mkdir(exist_ok=True,parents=True)
    def process(q):
        id=q['id'];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);rgb=np.array(Image.open(originals/(id+'.jpg')).convert('RGB'));assert rgb.shape[:2]==(3840,7680)
        lab=np.array(Image.open(prepared/(id+'-labels.png')));dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),np.uint8));role=q['role'];folder=out/role
        p,c,s=None,None,None
        if role=='train':
            d=np.load(fine/(id+'-fine.npz'));v=d['world'];k=d['valid']&np.isin(d['lab'],[0,1,2,3,4,5,6,7,8,9])&(np.linalg.norm(v-C,axis=-1)<135);shape=v.shape;pix=cv2.resize(rgb,(shape[1],shape[0]),interpolation=cv2.INTER_AREA);p=v[k];c=pix[k];s=d['agree'][k]
        views=[]
        for heading,pitch,M,world in directions:
            u,v=project(world@Q,rgb.shape[1],rgb.shape[0]);im=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
            lx,ly=project(world@Q,lab.shape[1],lab.shape[0]);labels=cv2.remap(lab,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(dynamic,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
            static=(dyn==0)&(labels!=255)&(ly<lab.shape[0]*.94);name=f'{id}_{heading}_{pitch}.jpg'
            Image.fromarray(im).save(folder/'images'/name,quality=94,subsampling=0);Image.fromarray(static.astype(np.uint8)*255).save(folder/'masks'/(name+'.png'))
            w2c_t=-M@(C-origin);quat=Rotation.from_matrix(M).as_quat();qw,qx,qy,qz=quat[3],*quat[:3]
            test=np.array([[0.,0.,1.],[-.4,.3,1.],[.5,-.5,2.]]);A=(M.T@test.T).T+(C-origin);assert np.max(abs(A@M.T+w2c_t-test))<1e-6
            views.append({'photoId':id,'role':role,'name':name,'quatWXYZ':[qw,qx,qy,qz],'translation':w2c_t.tolist(),'cameraWorldM':C.tolist(),'heading':heading,'pitch':pitch,'maskPixels':int(static.sum())})
        print(role,id,flush=True);return views,p,c,s
    with ThreadPoolExecutor(max_workers=workers) as ex:result=list(ex.map(process,rows))
    views=[v for q in result for v in q[0]];P=np.concatenate([q[1] for q in result if q[1] is not None])-origin;rgb=np.concatenate([q[2] for q in result if q[2] is not None]);sup=np.concatenate([q[3] for q in result if q[3] is not None])
    keys=np.floor(P/.055).astype(np.int32);_,inv=np.unique(keys,axis=0,return_inverse=True);n=np.bincount(inv);xyz=np.stack([np.bincount(inv,weights=P[:,i])/n for i in range(3)],axis=1);col=np.stack([np.bincount(inv,weights=rgb[:,i])/n for i in range(3)],axis=1).round().astype(np.uint8);keep=(n>=2)|(np.bincount(inv,weights=(sup>=2))>=1);xyz=xyz[keep];col=col[keep];assert len(xyz)>10000
    for role in ['train','holdout']:
        folder=out/role/'sparse/0';vv=[v for v in views if v['role']==role];(folder/'cameras.txt').write_text(f'1 PINHOLE {N} {N} {f:.10f} {f:.10f} {N/2-.5:.10f} {N/2-.5:.10f}\n')
        (folder/'images.txt').write_text(''.join(f'{i+1} '+' '.join(str(v) for v in q['quatWXYZ']+q['translation'])+' 1 '+q['name']+'\n\n' for i,q in enumerate(vv)))
        with open(folder/'cameras.bin','wb') as f0:f0.write(struct.pack('<QiiQQdddd',1,1,1,N,N,f,f,N/2-.5,N/2-.5))
        with open(folder/'images.bin','wb') as f0:
            f0.write(struct.pack('<Q',len(vv)))
            for i,q in enumerate(vv):f0.write(struct.pack('<i7di',i+1,*q['quatWXYZ'],*q['translation'],1));f0.write(q['name'].encode()+b'\0');f0.write(struct.pack('<Q',0))
        write_cloud(folder,xyz,col)
    report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; original privacy-blurred 7680x3840 images','worldOriginM':origin.tolist(),'size':N,'fovDegrees':88,'trainingPanoramas':len(train),'holdoutPanoramas':len(held),'trainingViews':len(train)*10,'holdoutViews':len(held)*10,'seedPoints':len(xyz),'views':views,'limits':'Parallel export only; train-only stereo seeds; no stored holdout depth. Identical source-role and projection conventions to serial exporter.'}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='views'})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['originals','prepared','fine','output']:p.add_argument(n,type=Path)
    p.add_argument('--min-z',type=float,required=True);p.add_argument('--max-z',type=float,required=True);p.add_argument('--size',type=int,default=1536);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    run(a.originals,a.prepared,a.fine,a.output,a.min_z,a.max_z,a.size,a.workers)
