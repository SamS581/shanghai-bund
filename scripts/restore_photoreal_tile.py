"""Selective restoration of frozen tile windows, avoiding entire-route depth decompression."""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
def rays(w,h):
    u,v=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/w,(np.arange(h,dtype=np.float32)+.5)/h)
    az=2*np.pi*u;el=(.5-v)*np.pi
    return np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],axis=-1)
def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('plan');p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('tiles',nargs='+');a=p.parse_args()
    plan=json.load(open(a.plan));chosen=[t for t in plan['tiles'] if t['id'] in a.tiles];assert len(chosen)==len(set(a.tiles))
    tr={v for t in chosen for v in t['trainIds']};he={v for t in chosen for v in t['holdoutIds']};assert not tr&he
    a.prepared.mkdir(parents=True,exist_ok=True);a.fine.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        m=json.load(z.open('poses.json'));allrows=m['poses'];rows=[r for r in allrows if r['id'] in tr|he]
        assert {r['id'] for r in rows if r['role']=='train'}==tr and {r['id'] for r in rows if r['role']=='holdout'}==he
        for q in rows:
            id=q['id'];role=q['role']
            for suf in ['-rgb.webp','-labels.png']:(a.prepared/(id+suf)).write_bytes(z.read(role+'/'+id+suf))
            if role=='holdout':assert 'depth/'+id+'.npz' not in z.namelist();continue
            d=np.load(io.BytesIO(z.read('depth/'+id+'.npz')));h,w=d['shape'];ix=d['index'];valid=np.zeros(h*w,bool);valid[ix]=True;depth=np.zeros(h*w,np.float32);depth[ix]=d['depth'];agree=np.zeros(h*w,np.uint8);agree[ix]=d['agree'];depth=depth.reshape(h,w)
            world=np.asarray(q['cameraLocalM'],np.float32)+(rays(w,h)@np.asarray(q['rotationCameraToWorld'],np.float32).T)*depth[...,None]
            lab=np.array(Image.open(a.prepared/(id+'-labels.png')).resize((w,h),Image.Resampling.NEAREST))
            # Uncompressed scratch only: exact same data, no expensive re-compression.
            np.savez(a.fine/(id+'-fine.npz'),world=world,lab=lab,valid=valid.reshape(h,w),depth=depth,agree=agree.reshape(h,w))
        (a.prepared/'poses.json').write_text(json.dumps({**m,'poses':rows,'expectedPoses':len(rows),'expectedHoldouts':len(he),'selectedTiles':a.tiles},indent=2))
    print('restored',len(tr),'train and',len(he),'heldout frames; only train depths')
if __name__=='__main__':main()
