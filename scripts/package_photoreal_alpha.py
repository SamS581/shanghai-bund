"""Archive a native alpha skyline dataset with whole-photo holdouts separate."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('prefix');p.add_argument('--wrapper',type=Path);a=p.parse_args();root=a.source;m=json.load(open(root/'manifest.json'));t=[v for v in m['views'] if v['role']=='train'];h=[v for v in m['views'] if v['role']=='holdout'];assert not {v['photoId'] for v in t}&{v['photoId'] for v in h};assert len(t)==m['trainingViews'] and len(h)==m['holdoutViews']
 ledger={}
 for role,rows in [('train',t),('holdout',h)]:
  name=a.prefix+('-GPU-Training.zip' if role=='train' else '-Holdout.zip')
  assert not (root/role/'masks').exists()
  for v in rows:
   path=root/role/'images'/v['name'];im=Image.open(path);assert im.mode=='RGBA' and im.size==(m['size'],m['size']);alpha=np.asarray(im)[...,3];assert (alpha==255).sum()==v['opaquePixels'] and np.all((alpha==0)|(alpha==255)) and v['originalResolution'];assert v['opaquePixels']>500
  with zipfile.ZipFile(name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
   z.write(root/'manifest.json','manifest.json')
   for f in sorted((root/role).rglob('*')):
    if f.is_file():z.write(f,f.relative_to(root))
   if role=='train' and a.wrapper:z.write(a.wrapper,a.wrapper.name)
  with zipfile.ZipFile(name) as z:
   assert z.testzip() is None
   assert not any(f.startswith('holdout/' if role=='train' else 'train/') for f in z.namelist())
  ledger[role]={'archive':name,'entries':len(rows),'sha256':hashlib.sha256(Path(name).read_bytes()).hexdigest(),'bytes':Path(name).stat().st_size}
  print(ledger[role],flush=True)
 Path(a.prefix+'-validation.json').write_text(json.dumps(ledger,indent=2))
if __name__=='__main__':main()
