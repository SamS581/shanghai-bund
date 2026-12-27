"""External OIDN 2.4.1 CPU denoising using actual Cycles linear HDR, albedo and normal.
Cycles can store the guide passes even when its packaged binary lacks built-in denoising.
Run Blender with view_layer.cycles.denoising_store_passes=True and OPEN_EXR_MULTILAYER.
Raw EXR is preserved. PNG preview uses Standard view with exposure zero; no artistic grade.
"""
from pathlib import Path
import argparse,tempfile,subprocess,time,json,hashlib
import numpy as np
import OpenEXR
from PIL import Image
from denoise_signal_physical_preview_1929 import pfm_write,pfm_read
def srgb(x):
 x=np.maximum(x,0);return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def main():
 p=argparse.ArgumentParser();p.add_argument('--oidn',required=True);p.add_argument('exr');a=p.parse_args()
 src=Path(a.exr);f=OpenEXR.File(str(src));C=f.channels();pfx=next(k.removesuffix('Combined')for k in C if k.endswith('.Combined'))
 color=C[pfx+'Combined'].pixels[:,:,:3].astype(np.float32)
 albedo=C[pfx+'Denoising Albedo'].pixels[:,:,:3].astype(np.float32)
 normals=np.stack([C[pfx+'Denoising Normal.'+k].pixels for k in 'XYZ'],-1).astype(np.float32)
 assert color.shape==albedo.shape==normals.shape and all(np.isfinite(x).all()for x in (color,albedo,normals))
 with tempfile.TemporaryDirectory()as d:
  a0,b0,c0,r=[Path(d)/x for x in ['color.pfm','albedo.pfm','normal.pfm','result.pfm']]
  for x,v in [(a0,color),(b0,albedo),(c0,normals)]:pfm_write(x,v)
  t=time.time()
  subprocess.run([a.oidn,'--device','cpu','--hdr',str(a0),'--alb',str(b0),'--nrm',str(c0),'--threads','3','--affinity','0','--quality','high','--output',str(r)],check=True)
  den=pfm_read(r);dt=time.time()-t
 assert np.isfinite(den).all() and den.shape==color.shape
 rawpng=src.with_name(src.stem+'-raw.png');out=src.with_name(src.stem+'-oidn-aux.png')
 for x,img in [(rawpng,color),(out,den)]:Image.fromarray(np.uint8(np.round(np.clip(srgb(img),0,1)*255))).save(x)
 rep={'limits':'Raw actual linear scene HDR and recorded Cycles feature passes. Denoised preview only; all validation can use raw. Standard sRGB transfer, no grading.','rawEXRSHA256':hashlib.sha256(src.read_bytes()).hexdigest(),'rawPNGSHA256':hashlib.sha256(rawpng.read_bytes()).hexdigest(),'outputSHA256':hashlib.sha256(out.read_bytes()).hexdigest(),'seconds':dt,'dimensions':list(color.shape[:2][::-1]),'normalRange':[float(normals.min()),float(normals.max())],'albedoRange':[float(albedo.min()),float(albedo.max())],'displayMAE':float(np.mean(abs(np.clip(srgb(color),0,1)-np.clip(srgb(den),0,1))))}
 out.with_suffix('.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
