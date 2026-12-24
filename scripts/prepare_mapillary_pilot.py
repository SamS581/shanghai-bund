"""Prepare a 35 m seam pilot; preserve entire held-out panorama positions.
Provider poses use a shared prior, and their absolute vertical datum is not surveyed.
Only public image-derived assets and aggregate calibration are distributed.
"""
import argparse,hashlib,json,math,zlib
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
from scipy.spatial.transform import Rotation
from PIL import Image
HOLDOUT={"1453959873564265","1875548183573593","1777575847706792"}
W,H=2048,1024
def ecef(lon,lat,h=0):
    lon,lat=np.radians([lon,lat]);a=6378137.;e2=6.69437999014e-3;N=a/np.sqrt(1-e2*np.sin(lat)**2)
    return np.array([(N+h)*np.cos(lat)*np.cos(lon),(N+h)*np.cos(lat)*np.sin(lon),(N*(1-e2)+h)*np.sin(lat)])
def enu(lon,lat):
    lon,lat=np.radians([lon,lat]);s,c=np.sin(lon),np.cos(lon);t,u=np.sin(lat),np.cos(lat)
    return np.array([[-s,c,0],[-t*c,-t*s,u],[u*c,u*s,t]])
def rays(w,h):
    u,v=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/w,(np.arange(h,dtype=np.float32)+.5)/h)
    az=2*np.pi*u;el=(.5-v)*np.pi
    return np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],axis=-1)
def project(x,w,h):
    d=np.linalg.norm(x,axis=-1)
    return ((np.arctan2(x[...,0],-x[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(x[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
def camera_poses(root,min_z=-61,max_z=-23,holdout=HOLDOUT):
    O=ecef(121.48613,31.2397);E=enu(121.48613,31.2397);T=np.array([[1,0,0],[0,0,1],[0,-1,0]])
    cat=json.load(open('data/reconstruction/mapillary-api-route.json'))['images'];out=[]
    for row in cat:
        if not min_z<=row['xzM'][1]<=max_z: continue
        id=row['id'];meta=json.load(open(root/(id+'.json')));cl=json.loads(zlib.decompress((root/(row['sequence']+'.cluster')).read_bytes()))[0]
        ref=cl['reference_lla'];off=E@(ecef(ref['longitude'],ref['latitude'],ref['altitude'])-O);frame=E@enu(ref['longitude'],ref['latitude']).T
        shot=min(cl['shots'].values(),key=lambda s:abs(s['capture_time']-meta['captured_at']/1000))
        assert abs(shot['capture_time']-meta['captured_at']/1000)<.11
        R=Rotation.from_rotvec(shot['rotation']).as_matrix();C=T@(frame@(-R.T@np.array(shot['translation']))+off)
        Q=T@frame@R.T@np.diag([-1,-1,1]);assert np.linalg.det(Q)>.999
        out.append({'id':id,'sequence':row['sequence'],'role':'holdout' if id in holdout else 'train','cameraLocalM':C.tolist(),'rotationCameraToWorld':Q.tolist()})
    return out
def segment(rgb,sess):
    # Rectify eight overlapping near-horizontal sectors and two vertical
    # directions. Accumulate class evidence per panorama pixel, not labels
    # from the distorted equirectangular input itself.
    N=480;f=N/2/np.tan(np.radians(56));g=rays(W,H)
    x,y=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,-(np.arange(N,dtype=np.float32)+.5-N/2)/f)
    scores=np.zeros((19,H,W),np.float32);weight=np.zeros((H,W),np.float32)
    for heading,pitch in [(i*np.pi/4,-.12) for i in range(8)]+[(0,-1.20),(0,1.20)]:
        front=np.array([np.cos(pitch)*np.sin(heading),np.sin(pitch),-np.cos(pitch)*np.cos(heading)],np.float32)
        right=np.array([np.cos(heading),0,np.sin(heading)],np.float32);up=np.cross(right,front)
        face=front+x[...,None]*right+y[...,None]*up
        px,py=project(face,rgb.shape[1],rgb.shape[0])
        pic=cv2.remap(rgb,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        inp=((pic.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)[None]
        pred=sess.run(None,{sess.get_inputs()[0].name:inp})[0][0]
        lab=np.argmax(pred,axis=0).astype(np.uint8);lab=cv2.resize(lab,(N,N),interpolation=cv2.INTER_NEAREST)
        d=g@front;mx=((g@right)/np.maximum(d,1e-5)*f+N/2-.5).astype(np.float32);my=(-(g@up)/np.maximum(d,1e-5)*f+N/2-.5).astype(np.float32)
        inside=(d>0)&(mx>=0)&(mx<N-1)&(my>=0)&(my<N-1);ww=np.where(inside,np.maximum(0,1-np.maximum(abs(mx-N/2),abs(my-N/2))/(N/2))**1.2,0).astype(np.float32)
        sample=cv2.remap(lab,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
        for k in range(19):scores[k]+=ww*(sample==k)
        weight+=ww
    lab=scores.argmax(0).astype(np.uint8);lab[weight<1e-6]=255
    return lab
def main():
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);opts=ort.SessionOptions();opts.intra_op_num_threads=5
    sess=ort.InferenceSession(str(a.model),opts,providers=['CPUExecutionProvider']);poses=camera_poses(a.cache);report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, Nov 20 2026','segmentationModel':'Xenova/segformer-b0-finetuned-cityscapes-512-1024','modelSHA256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'limits':'Provider pose shared prior; entire holdout colors, depth and points excluded from reconstruction; segmentation is approximate. Heldout segmentation allowed solely for evaluation.','poses':poses}
    for v in poses:
        id=v['id'];img=np.array(Image.open(a.cache/(id+'.jpg')).convert('RGB'));lab=segment(img,sess)
        # Privacy blurring supplied by imagery provider remains unchanged.
        im=cv2.resize(img,(3840,1920),interpolation=cv2.INTER_AREA);Image.fromarray(im).save(a.out/(id+'-rgb.webp'),quality=91,method=4)
        Image.fromarray(lab).save(a.out/(id+'-labels.png'))
        v['classCounts']={str(k):int((lab==k).sum()) for k in range(19)}
        print(v['role'],id,'C',np.round(v['cameraLocalM'],3),'dynamic',sum(v['classCounts'][str(k)] for k in range(11,19)),flush=True)
        (a.out/'poses.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
