"""Separate optional RGB-only OIDN preview; raw physical renders remain untouched.
Run CLI with a verified official v2.3.3 release, no source-photo input."""
from pathlib import Path
import argparse,subprocess,tempfile
from PIL import Image
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('oidn');ap.add_argument('images',nargs='+');args=ap.parse_args()
def put(p,a):
 with open(p,'wb')as f:f.write(f'PF\n{a.shape[1]} {a.shape[0]}\n-1.0\n'.encode());f.write(np.flipud(a).astype('<f4').tobytes())
def get(p):
 with open(p,'rb')as f:
  assert f.readline().strip()==b'PF';w,h=map(int,f.readline().split());s=float(f.readline());return np.flipud(np.fromfile(f,dtype='<f4' if s<0 else '>f4').reshape(h,w,3)).copy()
for fp in args.images:
 p=Path(fp);a=np.asarray(Image.open(p).convert('RGB'),np.float32)/255
 with tempfile.TemporaryDirectory()as t:
  x=Path(t)/'color.pfm';y=Path(t)/'output.pfm';put(x,a)
  subprocess.run([args.oidn,'--device','cpu','--ldr',str(x),'--srgb','--threads','2','--quality','high','--output',str(y)],check=True,stdout=subprocess.DEVNULL)
  b=(np.clip(get(y),0,1)*255+.5).astype(np.uint8);Image.fromarray(b).save(p.with_name(p.stem+'-oidn-rgb-preview.png'))
