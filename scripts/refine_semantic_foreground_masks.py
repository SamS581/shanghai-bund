"""Reject east-facing background and water mistakenly labeled as near-static.
Only training-view measured stereo depth may confirm east foreground, never holdout depth.
This yields stricter masks, and keeps previous semantic crop/pose contract.
"""
import argparse,io,json,zipfile
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
def main():
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('capture',type=Path);a=p.parse_args();cv2.setNumThreads(2)
    f=a.prepared/'manifest.json';m=json.load(open(f));N=m['size'];fx=N/2/np.tan(np.radians(m['fovDegrees']/2))
    yy,xx=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/fx,(np.arange(N,dtype=np.float32)+.5-N/2)/fx,indexing='ij');cam=np.stack([xx,yy,np.ones_like(xx)],-1)
    original=sum(v['maskPixels'] for v in m['views'] if v['role']=='train');support={}
    with zipfile.ZipFile(a.capture) as z:
        q={r['id']:r for r in json.load(z.open('poses.json'))['poses']}
        for v in m['views']:
            if v['role']!='train':continue
            id=v['photoId'];assert q[id]['role']=='train';name=v['name'];maskpath=a.prepared/'train/masks'/(Path(name).stem+'.png')
            quat=np.array(v['quatWXYZ']);R=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix().astype(np.float32);world=cam@R
            east=world[...,0]>.25*np.linalg.norm(world[...,::2],axis=-1)
            if not east.any():continue
            if id not in support:
                d=np.load(io.BytesIO(z.read('depth/'+id+'.npz')));h,w=d['shape'];s=np.zeros(h*w,np.uint8);s[d['index']]=np.uint8((d['depth']<35)&(d['depth']>1))*255
                support[id]=cv2.dilate(s.reshape(h,w),np.ones((7,7),np.uint8))
            s=support[id];d=world@np.array(q[id]['rotationCameraToWorld'],np.float32);length=np.linalg.norm(d,axis=-1)
            u=((np.arctan2(d[...,0],-d[...,2])%(2*np.pi))*s.shape[1]/(2*np.pi)-.5).astype(np.float32)
            w=((.5-np.arcsin(np.clip(d[...,1]/length,-1,1))/np.pi)*s.shape[0]-.5).astype(np.float32)
            observed=cv2.remap(s,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
            mask=np.array(Image.open(maskpath));mask[east&~observed]=0
            # Keep nonzero masks, including tiny confirmed fixtures.
            v['maskPixels']=int((mask==255).sum());Image.fromarray(mask).save(maskpath)
    m['semanticForegroundRefinement']={'eastRayThreshold':.25,'maximumCorroboratedDepthM':35,'minimumDepthM':1,'supportDilationPixels':7,'priorTrainEligiblePixels':original,'refinedTrainEligiblePixels':sum(v['maskPixels'] for v in m['views'] if v['role']=='train'),'zeroMaskCrops':[v['name'] for v in m['views'] if v['role']=='train' and v['maskPixels']==0],'holdoutMasks':'Independent semantic masks unchanged; no withheld depth used.'}
    f.write_text(json.dumps(m,indent=2));print(m['semanticForegroundRefinement'])
if __name__=='__main__':main()
