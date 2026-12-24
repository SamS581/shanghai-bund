"""Compact private working checkpoint of permitted prepared CC BY-SA imagery.
Store direct depth samples as float32 only, not entire dense world arrays or provider
clusters. Holdout pixels are labeled and remain excluded from fitting.
Restore into scratch for the next reconstruction session.
"""
import argparse,json,io,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from prepare_mapillary_pilot import rays
def build(a):
    old=json.load(open(a.old/'poses.json'))['poses'];new=json.load(open(a.south/'poses.json'))['poses'];od={p['id']:p for p in old};poses=sorted(old+[p for p in new if p['id'] not in od],key=lambda p:-p['cameraLocalM'][2]);assert len(poses)==a.expected_poses
    meta={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, November 2026','poses':poses,'expectedPoses':len(poses),'expectedHoldouts':sum(q['role']=='holdout' for q in poses),'format':'Sparse measured depth with per-view original resolution and pixel indices. Training data and whole-photo holdouts retained with original roles.'}
    with zipfile.ZipFile(a.archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr('poses.json',json.dumps(meta,indent=2)+'\n')
        for q in poses:
            id=q['id'];root=a.old if id in od else a.south;fine=a.oldfine if id in od else a.southfine;role=q['role']
            for suffix in ['-rgb.webp','-labels.png']:z.write(root/(id+suffix),role+'/'+id+suffix)
            if role=='train':
                f=np.load(fine/(id+'-fine.npz'));m=f['valid'];ix=np.flatnonzero(m);b=io.BytesIO();np.savez_compressed(b,shape=np.array(m.shape),index=ix.astype(np.uint32),depth=f['depth'].ravel()[ix].astype(np.float32),agree=f['agree'].ravel()[ix].astype(np.uint8))
                z.writestr('depth/'+id+'.npz',b.getvalue())
    with zipfile.ZipFile(a.archive) as z:assert z.testzip() is None
def restore(a):
    a.prepared.mkdir(exist_ok=True,parents=True);a.fine.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(a.archive) as z:
        meta=json.loads(z.read('poses.json'));poses=meta['poses'];assert len(poses)==meta.get('expectedPoses',46) and sum(q['role']=='holdout' for q in poses)==meta.get('expectedHoldouts',9)
        for q in poses:
            id=q['id'];role=q['role']
            for suffix in ['-rgb.webp','-labels.png']:(a.prepared/(id+suffix)).write_bytes(z.read(role+'/'+id+suffix))
            if role=='holdout':
                assert 'depth/'+id+'.npz' not in z.namelist();continue
            d=np.load(io.BytesIO(z.read('depth/'+id+'.npz')));h,w=d['shape'];ix=d['index'];valid=np.zeros(h*w,bool);valid[ix]=True;dep=np.zeros(h*w,np.float32);dep[ix]=d['depth'];ar=np.zeros(h*w,np.uint8);ar[ix]=d['agree'];depth=dep.reshape(h,w)
            P=np.asarray(q['cameraLocalM'],np.float32)+(rays(w,h)@np.asarray(q['rotationCameraToWorld'],np.float32).T)*depth[...,None]
            lab=cv2.resize(np.array(Image.open(a.prepared/(id+'-labels.png'))),(w,h),interpolation=cv2.INTER_NEAREST)
            np.savez_compressed(a.fine/(id+'-fine.npz'),world=P,lab=lab,valid=valid.reshape(h,w),depth=depth,agree=ar.reshape(h,w))
        (a.prepared/'poses.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();subs=p.add_subparsers(dest='action',required=True);b=subs.add_parser('build')
 for name in ['old','oldfine','south','southfine','archive']:b.add_argument(name,type=Path)
 b.add_argument('--expected-poses',type=int,default=46)
 r=subs.add_parser('restore')
 for name in ['archive','prepared','fine']:r.add_argument(name,type=Path)
 a=p.parse_args();(build if a.action=='build' else restore)(a)
