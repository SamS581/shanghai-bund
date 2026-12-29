"""Optional visual review copy of actual Cycles render using official Intel
Open Image Denoise CPU release. Raw framebuffer remains unchanged and all
geometry/source evaluation stays on raw outputs by default. This color-only
LDR filter does not reconstruct missing scene detail."""
import argparse,subprocess,hashlib,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
P=argparse.ArgumentParser();P.add_argument('images',nargs='+',type=Path);P.add_argument('--threads',type=int,default=2);a=P.parse_args()
root=Path('restore/oidn/oidn-2.5.1.x86_64.linux');exe=root/'bin/oidnDenoise'
if not exe.is_file():exe=Path('restore/oidn/bin/oidnDenoise')
assert exe.is_file(),'verified Open Image Denoise release required'
def write(p,x):
 with open(p,'wb') as f:f.write(f'PF\n{x.shape[1]} {x.shape[0]}\n-1.0\n'.encode());np.flipud(x).astype('<f4').tofile(f)
def read(p):
 with open(p,'rb')as f:
  assert f.readline().strip()==b'PF';w,h=map(int,f.readline().split());scale=float(f.readline());assert scale<0;return np.flipud(np.fromfile(f,'<f4').reshape(h,w,3))
for src in a.images:
 assert src.exists() and src.suffix.lower() in ('.png','.jpg')
 x=np.asarray(Image.open(src).convert('RGB'),np.float32)/255
 with tempfile.TemporaryDirectory() as td:
  inp=Path(td)/'input.pfm';out=Path(td)/'output.pfm';write(inp,x)
  subprocess.run([str(exe),'-d','cpu','--ldr',str(inp),'--srgb','-o',str(out),'--threads',str(a.threads),'--maxmem','700','-q','high'],check=True,stdout=subprocess.DEVNULL)
  y=read(out);assert y.shape==x.shape and np.isfinite(y).all()
 p=src.with_name(src.stem+'-oidn-visual'+'.png');Image.fromarray(np.uint8(np.clip(y*255+.5,0,255))).save(p)
 print(src.name,'filtered copy',p.name,'mean absolute RGB change',float(np.mean(abs(x-y))),flush=True)
