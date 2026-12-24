"""Prepare a separate, supervised static foreground field.
Retain actual near geometry, not large splats trying to explain the sky,
water, distant Pudong labels or the independently fitted pavement.
Whole-photo roles remain frozen. Holdout RGB stays in the separate eval package.
"""
import argparse,io,json,shutil,struct,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from augment_photoreal_seeds import write_cloud
def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset',type=Path);ap.add_argument('capture',type=Path);ap.add_argument('ground',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();cv2.setNumThreads(2)
    m=json.load(open(a.dataset/'manifest.json'));g=json.load(open(a.ground));N=m['size'];f=N/2/np.tan(np.radians(m['fovDegrees']/2));origin=np.array(m['worldOriginM'])
    with zipfile.ZipFile(a.capture) as z:
        q={r['id']:r for r in json.load(z.open('poses.json'))['poses']}
        yy,xx=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f,indexing='ij');cams=np.stack([xx,yy,np.ones_like(xx)],-1)
        outrows=[];labels={}
        for v in m['views']:
            id=v['photoId'];role=v['role'];assert q[id]['role']==role
            if id not in labels:labels[id]=np.array(Image.open(io.BytesIO(z.read(role+'/'+id+'-labels.png'))))
            lab=labels[id];quat=np.array(v['quatWXYZ']);R=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix().astype(np.float32)
            world=cams@R;d=world@np.array(q[id]['rotationCameraToWorld'],np.float32);length=np.linalg.norm(d,axis=-1)
            u=((np.arctan2(d[...,0],-d[...,2])%(2*np.pi))*lab.shape[1]/(2*np.pi)-.5).astype(np.float32)
            w=((.5-np.arcsin(np.clip(d[...,1]/length,-1,1))/np.pi)*lab.shape[0]-.5).astype(np.float32)
            label=cv2.remap(lab,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
            name=v['name'];original=a.dataset/role/'masks'/(name+'.png')
            if not original.exists():original=a.dataset/role/'masks'/(Path(name).stem+'.png')
            original=np.asarray(Image.open(original).convert('L'))==255
            # East-facing building label is far Pudong, trained in shared distant layer.
            # Keep fence, lamps, vegetation and other close fixtures on the river side.
            east=world[...,0]>.55*np.linalg.norm(world[...,::2],axis=-1)
            mask=original&np.isin(label,[2,3,4,5,6,7,8,9])&~(east&(label==2))
            # Conservative erosion prevents color from the excluded sky/water boundary leaking.
            mask=cv2.erode((mask*255).astype(np.uint8),np.ones((5,5),np.uint8))
            count=int((mask==255).sum())
            if count<N*N*.005 and role=='train':continue
            folder=a.output/role
            for d0 in ['images','masks','sparse/0']:(folder/d0).mkdir(parents=True,exist_ok=True)
            shutil.copyfile(a.dataset/role/'images'/name,folder/'images'/name)
            Image.fromarray(mask).save(folder/'masks'/((Path(name).stem if role=='train' else name)+'.png'))
            outrows.append({**v,'maskPixels':count})
        with open(a.dataset/'train/sparse/0/points3D.ply','rb') as f0:
            while f0.readline().strip()!=b'end_header':pass
            points=np.fromfile(f0,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
        xyz=points['xyz'];world=xyz+origin;A,B,C=g['planeYXZ'];dy=world[:,1]-(A*world[:,0]+B*world[:,2]+C)
        use=(np.linalg.norm(xyz,axis=1)<135)&(abs(dy)>.18)&(dy>-2.5)
        for role in ['train','holdout']:
            folder=a.output/role/'sparse/0';vv=[v for v in outrows if v['role']==role]
            (folder/'cameras.txt').write_text(f'1 PINHOLE {N} {N} {f:.10f} {f:.10f} {N/2-.5:.10f} {N/2-.5:.10f}\n')
            with open(folder/'cameras.bin','wb') as f0:f0.write(struct.pack('<QiiQQdddd',1,1,1,N,N,f,f,N/2-.5,N/2-.5))
            with open(folder/'images.bin','wb') as f0:
                f0.write(struct.pack('<Q',len(vv)))
                for i,v in enumerate(vv):f0.write(struct.pack('<i7di',i+1,*v['quatWXYZ'],*v['translation'],1));f0.write(v['name'].encode()+b'\0');f0.write(struct.pack('<Q',0))
            if role=='train':write_cloud(folder,xyz[use],points['rgb'][use])
        t=[v for v in outrows if v['role']=='train'];h=[v for v in outrows if v['role']=='holdout'];assert not {v['photoId'] for v in t}&{v['photoId'] for v in h}
        # Drop wholly masked heldout crops (no eligible pixels, undefined metrics).
        h=[v for v in h if v['maskPixels']>0]
        report={**m,'views':t+h,'trainingViews':len(t),'holdoutViews':len(h),'seedPoints':int(use.sum()),'sourceSeedPoints':len(xyz),'trainingPanoramas':len({v['photoId'] for v in t}),'holdoutPanoramas':len({v['photoId'] for v in h}),'limits':'Separate near-static field using existing semantic labels 2–9; east-facing building pixels excluded as far skyline heuristic. Ground-pavement and sky/water are separate representations. Seed centers within 0.18m of fitted plane excluded. No heldout RGB in training package.'}
        (a.output/'manifest.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='views'})
if __name__=='__main__':main()
