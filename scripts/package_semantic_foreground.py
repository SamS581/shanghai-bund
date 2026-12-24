"""Validate and archive strict train and holdout datasets separately."""
import argparse,hashlib,json,struct,zipfile
from pathlib import Path
from PIL import Image
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('prefix');a=p.parse_args()
 root=a.source;m=json.load(open(root/'manifest.json'));train=[v for v in m['views'] if v['role']=='train' and v['maskPixels']>0];held=[v for v in m['views'] if v['role']=='holdout' and v['maskPixels']>0]
 assert not {v['photoId'] for v in train}&{v['photoId'] for v in held}
 m.update(views=train+held,trainingViews=len(train),holdoutViews=len(held),trainingPanoramas=len({v['photoId'] for v in train}),holdoutPanoramas=len({v['photoId'] for v in held}))
 for role,rows in [('train',train),('holdout',held)]:
  sparse=root/role/'sparse/0';name=a.prefix+('-GPU-Training.zip' if role=='train' else '-Holdout.zip')
  with zipfile.ZipFile(name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
   z.writestr('manifest.json',json.dumps(m,indent=2))
   for v in rows:
    n=v['name'];mask=root/role/'masks'/((Path(n).stem if role=='train' else n)+'.png')
    image=root/role/'images'/n;arr=np.asarray(Image.open(mask));assert image.exists() and int((arr==255).sum())==v['maskPixels'] and np.all((arr==0)|(arr==255))
    z.write(image,image.relative_to(root));z.write(mask,mask.relative_to(root))
   data=bytearray(struct.pack('<Q',len(rows)))
   for i,v in enumerate(rows):data.extend(struct.pack('<i7di',i+1,*v['quatWXYZ'],*v['translation'],1));data.extend(v['name'].encode()+b'\0');data.extend(struct.pack('<Q',0))
   z.writestr(role+'/sparse/0/images.bin',data)
   for file in ['cameras.bin','cameras.txt']+(['points3D.bin','points3D.ply'] if role=='train' else []):z.write(sparse/file,role+'/sparse/0/'+file)
  print(name,hashlib.sha256(open(name,'rb').read()).hexdigest(),len(rows),flush=True)
 (root/'verified-final-manifest.json').write_text(json.dumps(m,indent=2));print({k:v for k,v in m.items() if k!='views'},flush=True)
if __name__=='__main__':main()
