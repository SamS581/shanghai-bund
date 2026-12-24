"""Rebuild training inputs from tracked, measured-only packed depth and
freshly acquired source panoramas. This avoids depending on scratch caches.
Excludes all inferred and shared-ground depth flags; segmentation uses the
original provider-blurred imagery. Whole holdouts never supply depth.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
from PIL import Image
from prepare_mapillary_pilot import rays,segment

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path);p.add_argument('model',type=Path)
    p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path)
    a=p.parse_args();a.prepared.mkdir(parents=True,exist_ok=True);a.fine.mkdir(parents=True,exist_ok=True)
    meta=json.load(open('data/reconstruction/mapillary-route.json'))
    old=json.load(open('data/reconstruction/mapillary-pilot-split.json'))['poses']
    north=json.load(open('data/reconstruction/mapillary-north-poses.json'))['poses']
    poses={q['id']:q for q in old+north}
    byid={q['id']:q for q in meta['views']}
    assert set(byid).isdisjoint(meta['wholeHoldoutIds'])
    assert set(poses)==set(byid)|set(meta['wholeHoldoutIds'])
    assert sum(q['role']=='train' for q in poses.values())==23
    cv2.setNumThreads(2)
    options=ort.SessionOptions();options.intra_op_num_threads=3
    session=ort.InferenceSession(str(a.model),options,providers=['CPUExecutionProvider'])
    rows=[]
    for id,p in poses.items():
        rgbPath=a.prepared/(id+'-rgb.webp');labPath=a.prepared/(id+'-labels.png')
        if not rgbPath.exists() or not labPath.exists():
            im=np.array(Image.open(a.cache/(id+'.jpg')).convert('RGB'))
            assert im.shape==(3840,7680,3)
            lab=segment(im,session)
            Image.fromarray(cv2.resize(im,(3840,1920),interpolation=cv2.INTER_AREA)).save(rgbPath,quality=91,method=3)
            Image.fromarray(lab).save(labPath)
        else:lab=np.array(Image.open(labPath))
        row={'id':id,'role':p['role']}
        if p['role']=='train':
            q=byid[id]
            D=np.array(Image.open(Path('public')/(q['assetBase']+'-depth.webp')).convert('RGB'))
            depth=.4*np.exp((D[...,0].astype(np.float32)*256+D[...,1])/65535*np.log(1800/.4))
            valid=(D[...,2]==255)
            h,w=valid.shape
            label=cv2.resize(lab,(w,h),interpolation=cv2.INTER_NEAREST)
            mask=cv2.dilate(np.uint8((label>=11)&(label<=18)),np.ones((5,5),np.uint8))>0
            valid&=~mask&(label!=255)&(label!=10)
            world=np.asarray(p['cameraLocalM'],np.float32)+(rays(w,h)@np.asarray(p['rotationCameraToWorld'],np.float32).T)*depth[...,None]
            # Packed flags do not retain the original number of agreeing
            # reference views. Record 1 (direct stereo verified), not 2.
            np.savez_compressed(a.fine/(id+'-fine.npz'),world=world,lab=label,valid=valid,depth=depth,agree=valid.astype(np.uint8))
            row['directStereoPixels']=int(valid.sum())
        else:assert not (a.fine/(id+'-fine.npz')).exists()
        rows.append(row);print(row,flush=True)
    ordered=sorted(poses.values(),key=lambda p:-p['cameraLocalM'][2])
    (a.prepared/'poses.json').write_text(json.dumps({'source':meta['source'],'poses':ordered},indent=2)+'\n')
    (a.prepared/'restore-report.json').write_text(json.dumps({'source':meta['source'],'segmentationSHA256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'rows':rows,'limits':'Measured stereo B=255 only; no inferred depth, no original agreement count, whole holdouts have no depth.'},indent=2)+'\n')
if __name__=='__main__':main()
