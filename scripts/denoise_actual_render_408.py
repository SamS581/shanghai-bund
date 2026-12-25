"""Denoise actual rendered RGB using official CPU Intel OIDN. This is
render-noise removal only: no scene editing, generative fill, inpainting or
texture synthesis. Retain raw render and compare fine detail. Supports
auxiliary albedo/normal for later render-pass captures."""
import numpy as np,subprocess,sys
from PIL import Image
from pathlib import Path
OIDN=Path('/tmp/oidn-408/oidn-2.3.3.x86_64.linux/bin/oidnDenoise')
def pfm_write(path,a):
 a=np.asarray(a,dtype='<f4');h,w=a.shape[:2]
 with open(path,'wb') as f:f.write(f'PF\n{w} {h}\n-1.0\n'.encode());f.write(np.flipud(a).tobytes())
def pfm_read(path):
 with open(path,'rb') as f:
  assert f.readline().strip()==b'PF';w,h=map(int,f.readline().split());sc=float(f.readline());a=np.frombuffer(f.read(),dtype='<f4' if sc<0 else '>f4').reshape(h,w,3);return np.flipud(a)
for name in sys.argv[1:]:
 p=Path(name);a=np.asarray(Image.open(p).convert('RGB')).astype('f4')/255;inp=p.with_suffix('.pfm');out=p.with_name(p.stem+'-oidn.pfm');pfm_write(inp,a)
 subprocess.run([str(OIDN),'-d','cpu','--ldr',str(inp),'--srgb','-q','high','--threads','4','-o',str(out)],check=True)
 b=pfm_read(out);Image.fromarray(np.uint8(np.clip(b*255+.5,0,255))).save(p.with_name(p.stem+'-oidn.png'));inp.unlink();out.unlink()
