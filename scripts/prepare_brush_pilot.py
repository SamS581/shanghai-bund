"""Stage the verified train-only pilot for the pinned Brush 0.3.0 release.
Brush finds masks by image stem, so COLMAP's name.jpg.png masks must become name.png.
"""
import argparse, hashlib, json, shutil
from pathlib import Path
from PIL import Image
import numpy as np
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def stage(src,dst):
    src=Path(src);dst=Path(dst)
    m=json.load(open(src/'manifest.json'));rows=[v for v in m['views'] if v['role']=='train']
    testids={v['photoId'] for v in m['views'] if v['role']=='holdout'}
    assert len(rows)==m['trainingViews'] and len({v['photoId'] for v in rows})==m['trainingPanoramas']
    size=m['size'];shape=(size,size) if isinstance(size,int) else (size[1],size[0])
    assert not any(v['photoId'] in testids for v in rows)
    images=dst/'train/images';masks=dst/'train/masks';sparse=dst/'train/sparse/0'
    for d in (images,masks,sparse):d.mkdir(parents=True,exist_ok=True)
    ledger=[]
    for v in rows:
        name=v['name'];a=src/'train/images'/name;b=src/'train/masks'/(name+'.png')
        if not b.exists():b=src/'train/masks'/(Path(name).stem+'.png')
        target=images/name;mt=masks/(Path(name).stem+'.png')
        assert a.exists() and b.exists()
        shutil.copyfile(a,target);shutil.copyfile(b,mt)
        with Image.open(mt) as im:
            msk=np.asarray(im.convert('L'));assert msk.shape==shape
            assert np.count_nonzero(msk==255)==v['maskPixels'] and np.all((msk==0)|(msk==255))
        ledger.append({'name':name,'mask':mt.name,'imageSha256':sha(target),'maskSha256':sha(mt),'eligiblePixels':v['maskPixels']})
    # One unambiguous COLMAP binary dataset (no duplicate text reconstruction).
    for name in ['cameras.bin','images.bin','points3D.bin']:
        shutil.copyfile(src/'train/sparse/0'/name,sparse/name)
    assert len(list(images.iterdir()))==len(rows) and len(list(masks.iterdir()))==len(rows)
    assert not any(p.name.startswith(tuple(testids)) for p in images.iterdir())
    m={**m,'views':rows,'holdoutCropsIncluded':0}
    (dst/'training-manifest.json').write_text(json.dumps(m,indent=2))
    (dst/'verified-input.json').write_text(json.dumps({'views':ledger,'seedCount':m['seedPoints'],'sparse':{p.name:sha(p) for p in sparse.iterdir()},'source':'Mapillary andreymaznyak CC BY-SA 4.0'},indent=2))
    return len(ledger)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');a=p.parse_args();print('verified',stage(a.source,a.destination),'training images and masks')
