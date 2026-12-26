"""Rasterize the same near physical façade at each calibrated source camera."""
import numpy as np,json,subprocess
from pathlib import Path
from PIL import Image
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-west-native-facade-1674'
for i in (65,60,73):
 subprocess.run(['/tmp/raster_signal_skyline_depth_1672',str(O/f'source{i}-west-triangles-private.f32'),str(O/f'source{i}-west-depth-private.f32')],check=True)
 d=np.fromfile(O/f'source{i}-west-depth-private.f32','<f4').reshape(1200,1800);ok=np.isfinite(d);alpha=np.asarray(Image.open(O/f'source{i}-west-architecture-alpha-private.png'))[:,:,3]>127
 Image.fromarray(np.uint16(np.where(ok,np.clip(d,0,255.99)*65535/256,65535))).save(O/f'source{i}-west-depth-private.png')
 r=json.load(open(O/f'source{i}-west-depth-export-public.json'));r.update({'photoArchitectureMaskPixels':int(alpha.sum()),'modelDepthPixels':int(ok.sum()),'overlapPixels':int((alpha&ok).sum()),'supportedModelDepthFraction':float((alpha&ok).sum()/max(1,ok.sum())),'depthNormalizationM':256});(O/f'source{i}-west-depth-export-public.json').write_text(json.dumps(r,indent=2));print(r)
