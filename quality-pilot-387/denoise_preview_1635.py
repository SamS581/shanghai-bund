"""RGB-only OIDN preview for actual rendered frames, keep raw PNG unchanged.
Not a measurement pass, not a source-pixel reconstruction."""
from pathlib import Path
from PIL import Image
import numpy as np,subprocess,argparse
ap=argparse.ArgumentParser();ap.add_argument('paths',nargs='+');ap.add_argument('--oidn',default='/tmp/oidn-408/bin/oidnDenoise');args=ap.parse_args()
def writepfm(f,a):
 h,w,c=a.shape;assert c==3
 with open(f,'wb')as wout:wout.write(f'PF\n{w} {h}\n-1.0\n'.encode());np.flipud(a).astype('<f4').tofile(wout)
def readpfm(f):
 with open(f,'rb')as inp:
  assert inp.readline().strip()==b'PF';w,h=map(int,inp.readline().split());sc=float(inp.readline());a=np.fromfile(inp,'<f4' if sc<0 else '>f4').reshape(h,w,3);return np.flipud(a)
for path in args.paths:
 p=Path(path);a=np.asarray(Image.open(p).convert('RGB'),np.float32)/255;tmp=p.with_suffix('.pfm');t2=p.with_name(p.stem+'-oidn-test.pfm');writepfm(tmp,a)
 subprocess.run([args.oidn,'--device','cpu','--ldr',str(tmp),'--srgb','--output',str(t2),'--threads','2'],check=True)
 out=p.with_name(p.stem+'-oidn-rgb-preview.png');Image.fromarray(np.uint8(np.clip(readpfm(t2),0,1)*255+.5)).save(out);tmp.unlink();t2.unlink();print(out)
