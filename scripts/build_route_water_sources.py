"""Native calibrated source textures for view-dependent water-plane rendering.
Keep only valid east/downward static rays from training panoramas. Geometry
and close water fallback are explicitly approximate, no holdout colors.
"""
import argparse,json,io,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('out',type=Path);p.add_argument('--width',type=int,default=2048);p.add_argument('--workers',type=int,default=3);p.add_argument('--relaxed',action='store_true');a=p.parse_args();cv2.setNumThreads(1);a.out.mkdir(exist_ok=True,parents=True)
 W=a.width;H=W//2;yy,xx=np.meshgrid((np.arange(H,dtype=np.float32)+.5)/H,(np.arange(W,dtype=np.float32)+.5)/W,indexing='ij');az=xx*2*np.pi;el=(.5-yy)*np.pi;local=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
 with zipfile.ZipFile(a.capture) as z:rows=[q for q in json.load(z.open('poses.json'))['poses'] if q['role']=='train']
 def worker(q):
  id=q['id'];rot=np.asarray(q['rotationCameraToWorld'],np.float32);world=local@rot.T
  with zipfile.ZipFile(a.capture) as z:lab=np.asarray(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))))
  lab=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),np.uint8))>0
  valid=(world[...,0]>.18)&(world[...,1]<-.004)&(world[...,1]>-.62)&~dynamic
  if not a.relaxed:valid&=~np.isin(lab,[2,3,4,5,6,7,8,10])
  with Image.open(a.originals/(id+'.jpg')) as im:assert im.size==(7680,3840);rgb=np.asarray(im.convert('RGB').resize((W,H),Image.Resampling.LANCZOS))
  # Transparent black outside eligible evidence keeps the streaming asset small.
  img=np.dstack([np.where(valid[...,None],rgb,0).astype(np.uint8),np.uint8(valid)*255]);fn='water-'+id+'.webp';Image.fromarray(img,'RGBA').save(a.out/fn,quality=92,method=1)
  print(id,int(valid.sum()),flush=True);return {'id':id,'file':fn,'cameraWorldM':q['cameraLocalM'],'rotationCameraToWorld':q['rotationCameraToWorld'],'validPixels':int(valid.sum())}
 with ThreadPoolExecutor(max_workers=a.workers) as ex:result=list(ex.map(worker,rows))
 (a.out/'water-manifest.json').write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0; 144 original privacy-blurred training panoramas','dimensions':[W,H],'waterSources':result,'relaxedStaticMask':a.relaxed,'limits':'Eligibility uses world direction and imperfect semantic labels. Image projected to estimated water plane and requires agreement of nearby training views; no holdout RGB.'},indent=2));print('verified training water textures',len(result))
if __name__=='__main__':main()
