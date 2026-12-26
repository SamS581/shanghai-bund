"""Depth-gate the complete corrected front architecture and new wing."""
import numpy as np,json,subprocess
from PIL import Image
from pathlib import Path
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';S=J/'signal-west-native-facade-1674';O=J/'signal-west-physical-texture-1678'
for i in(60,65,73):
 subprocess.run(['/tmp/raster_signal_skyline_depth_1672',str(O/f'source{i}-full-west-triangles-private.f32'),str(O/f'source{i}-full-west-depth-private.f32')],check=True);d=np.fromfile(O/f'source{i}-full-west-depth-private.f32','<f4').reshape(1200,1800);ok=np.isfinite(d);alpha=np.asarray(Image.open(S/f'source{i}-west-architecture-alpha-private.png'))[:,:,3]>127
 Image.fromarray(np.uint16(np.where(ok,np.clip(d,0,255.99)*65535/256,65535))).save(O/f'source{i}-full-west-depth-private.png')
 r=json.load(open(O/f'source{i}-full-west-depth-public.json'));r.update({'priorCorrectedModelDepthPixels':r['modelDepthPixels'],'priorCorrectedOverlapPixels':r['overlapPixels'],'modelDepthPixels':int(ok.sum()),'overlapPixels':int((alpha&ok).sum()),'supportedModelDepthFraction':float((alpha&ok).sum()/max(1,ok.sum()))});(O/f'source{i}-full-west-depth-public.json').write_text(json.dumps(r,indent=2));print(i,r['overlapPixels'],r['supportedModelDepthFraction'])
