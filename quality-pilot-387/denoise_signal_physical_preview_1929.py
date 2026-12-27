"""Optional CPU ray-tracing preview denoiser; raw render remains the validation input.
External Intel Open Image Denoise 2.4.1 CLI from the official RenderKit release.
LDR sRGB only; no auxiliary normal/albedo passes are available for these already-rendered PNGs.
No new image content or geometry is synthesized. Preserve source raw PNGs.
"""
import argparse,hashlib,tempfile,subprocess,time,json
from pathlib import Path
from PIL import Image
import numpy as np
def pfm_write(p,a):
 h,w,_=a.shape
 with open(p,'wb')as f:f.write(f'PF\n{w} {h}\n-1.0\n'.encode());np.flipud(a).astype('<f4').tofile(f)
def pfm_read(p):
 with open(p,'rb')as f:
  assert f.readline().strip()==b'PF';w,h=map(int,f.readline().split());scale=float(f.readline());a=np.fromfile(f,dtype='<f4'if scale<0 else'>f4')
 return np.flipud(a.reshape(h,w,3)).copy()
def main():
 p=argparse.ArgumentParser();p.add_argument('--oidn',required=True);p.add_argument('images',nargs='+');a=p.parse_args()
 for item in a.images:
  src=Path(item);img=np.asarray(Image.open(src).convert('RGB'),dtype=np.float32)/255.;out=src.with_name(src.stem+'-oidn.png')
  with tempfile.TemporaryDirectory()as d:
   x=Path(d)/'input.pfm';y=Path(d)/'output.pfm';pfm_write(x,img);t=time.time()
   subprocess.run([a.oidn,'--device','cpu','--ldr',str(x),'--srgb','--quality','high','--threads','3','--affinity','0','--output',str(y)],check=True)
   recovered=pfm_read(y);assert recovered.shape==img.shape and np.isfinite(recovered).all()
   Image.fromarray(np.uint8(np.round(np.clip(recovered,0,1)*255))).save(out)
  report={'rawSHA256':hashlib.sha256(src.read_bytes()).hexdigest(),'denoisedSHA256':hashlib.sha256(out.read_bytes()).hexdigest(),'imageWH':list(img.shape[:2][::-1]),'meanAbsoluteDisplayColorChange':float(np.abs(recovered-img).mean()),'seconds':time.time()-t,'method':'OIDN 2.4.1 CPU RT high quality, LDR sRGB, no auxiliary passes. Raw images preserved, independent comparison uses raw.'}
  print(json.dumps(report,indent=2));out.with_suffix('.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
